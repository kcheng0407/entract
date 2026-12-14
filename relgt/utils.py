import random
import os
import json
import hashlib
import multiprocessing as mp
from multiprocessing import cpu_count
from tqdm import tqdm
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
import h5py
import gc

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import Dataset

import torch_frame
from torch_geometric.data import HeteroData
from sentence_transformers import SentenceTransformer

from relbench.base import Dataset, EntityTask
from relbench.modeling.graph import get_node_train_table_input

from collections import defaultdict

# Sampler state. It is built once in the main process and handed to the precompute workers.
GLOBAL_ADJ = None                    # node type -> per-row set of (type, idx) neighbors
GLOBAL_ALL_NODES = None              # every (type, idx) in the graph
GLOBAL_STATIC_NODES = None           # rows of tables without a time column (padding pool)
GLOBAL_SIDE_INDEX = None             # event row -> its first-parent and second-parent rows
GLOBAL_ACCOUNT_FLOW = None           # parent row -> the event rows it takes part in
GLOBAL_PROFILE_HISTORY_FLOW = None   # entity row -> its rows in the history table
GLOBAL_DATA = None

# Entity-level tasks (rel-f1, rel-event) read the profile branch's history from a separate table
# that the task adapter exposes as "profile_history" (relbench_shim.py). The trainer stores that
# node type here before sampling. It stays None for interaction-level tasks, where the history
# of each parent is its earlier rows in the seed's own table.
PROFILE_HISTORY_NODE_TYPE = None

# Layout version of the token caches; part of every cache's fingerprint.
SAMPLER_SCHEMA_VERSION = 1

# Context constructions. The graph is always the adapter's view of a task: the seed table
# "transaction" (an event row with two parents) and the parent tables "profile" and "merchant".
# In the code the first parent is the "sender" side and the second the "receiver" side.
SUPPORTED_SAMPLE_STRATEGIES = {
    "random_2hop",               # RelGT: uniform over the time-respecting 2-hop neighborhood
    "recent_2hop",               # recency ranking
    "recent+sided_2hop",         # recency ranking with side balancing
    "edge_agg_full_sided_2hop",  # recency ranking, side balancing and the counterparty bound
    "sided_3hop",                # uniform with side balancing over 3 hops (context analysis)
    "recent+sided_3hop",         # recency ranking with side balancing over 3 hops (context analysis)
    # The same tokens as the base construction, plus the history lists of the profile branch.
    "random_2hop_profile",
    "recent_2hop_profile",
    "recent+sided_2hop_profile",
}

# Constructions with the counterparty bound store a group id per token, so that the model can
# pool an event and its counterparty into one token.
BOUNDED_SAMPLE_STRATEGIES = {"edge_agg_full_sided_2hop"}

# Number of history rows per parent for the profile branch (2M rows per seed).
PROFILE_M = 50

# Constructions whose caches hold the history lists of the profile branch.
PROFILE_SAMPLE_STRATEGIES = {
    "edge_agg_full_sided_2hop",
    "random_2hop_profile",
    "recent_2hop_profile",
    "recent+sided_2hop_profile",
}

# A "*_profile" construction must have exactly the tokens of its base construction, so that the
# profile branch is the only difference between the two arms. The construction name selects the
# sampler and is hashed into the per-seed random seed, so both use the base name.
_PROFILE_BASE_TOKEN_STRATEGY = {
    "random_2hop_profile": "random_2hop",
    "recent_2hop_profile": "recent_2hop",
    "recent+sided_2hop_profile": "recent+sided_2hop",
}


def _base_token_strategy(strategy: str) -> str:
    return _PROFILE_BASE_TOKEN_STRATEGY.get(strategy, strategy)


class GloveTextEmbedding:
        def __init__(self, device: torch.device):
            self.model = SentenceTransformer("sentence-transformers/average_word_embeddings_glove.6B.300d", device=device)
        
        def __call__(self, sentences: List[str]) -> Tensor:
            return torch.from_numpy(self.model.encode(sentences))

def ceil_graph_times_to_seconds(data, db) -> dict:
    """Round every node time up to the second, from the table's own timestamps.

    RelBench's make_pkey_fkey_graph stores node times as unix seconds, rounded down. Seed
    times are whole seconds and the sampler admits a node when node_time <= seed_time, so a
    row stamped a fraction of a second after its seed is stored at the seed's own second and
    is admitted. On rel-event such rows lie inside the label window of the seed. After
    rounding up, node_time <= seed_time holds exactly when the true time is not after the
    seed. Data with whole-second timestamps is unchanged. Returns {table: rows changed}.
    """
    changed = {}
    for name, tb in db.table_dict.items():
        if not tb.time_col or name not in data.node_types or not hasattr(data[name], "time"):
            continue
        ts = pd.to_datetime(tb.df[tb.time_col], utc=True)
        cur = data[name].time.detach().cpu().numpy().astype(np.int64)
        assert len(cur) == len(ts), (name, len(cur), len(ts))
        ns = ts.astype("int64").to_numpy()
        ceil_s = np.where(ts.isna().to_numpy(), cur, -((-ns) // 1_000_000_000))
        diff = ceil_s - cur
        assert diff.min() >= 0 and diff.max() <= 1, (name, int(diff.min()), int(diff.max()))
        n = int((diff != 0).sum())
        if n:
            data[name].time = torch.from_numpy(ceil_s.astype(np.int64))
        changed[name] = n
    return changed


def build_adjacency_hetero(hetero_data: HeteroData, undirected: bool = True):
    adjacency = {
        node_type: [set() for _ in range(hetero_data[node_type].num_nodes)]
        for node_type in hetero_data.node_types
    }
    for edge_type in hetero_data.edge_types:
        src_type, _, dst_type = edge_type
        if 'edge_index' not in hetero_data[edge_type]:
            continue
        edge_index = hetero_data[edge_type].edge_index
        src_list = edge_index[0].tolist()
        dst_list = edge_index[1].tolist()
        for s, d in zip(src_list, dst_list):
            adjacency[src_type][s].add((dst_type, d))
            if undirected:
                adjacency[dst_type][d].add((src_type, s))
    return adjacency

class _CompactSideIndex:
    """Array-backed side index with the interface of the plain dict (see build_side_index).

    One dict with two sets per event row takes several GB on rel-avito, and every precompute
    worker ends up with its own copy. Four numpy arrays hold the same information in about
    100 MB and are shared between workers. This form requires at most one parent per side of
    an event; build_side_index falls back to the dict otherwise.
    """

    __slots__ = ("_types", "_send_t", "_send_i", "_recv_t", "_recv_i")

    def __init__(self, n, types, send_t, send_i, recv_t, recv_i):
        self._types = types          # node type names; the position is the type code
        self._send_t, self._send_i = send_t, send_i
        self._recv_t, self._recv_i = recv_t, recv_i

    def get(self, tx_idx, default=None):
        try:
            st = self._send_t[tx_idx]
            rt = self._recv_t[tx_idx]
        except (IndexError, TypeError):
            return default
        if st < 0 and rt < 0:
            return default if default is not None else {"sender": set(), "receiver": set()}
        return {
            "sender": {(self._types[st], int(self._send_i[tx_idx]))} if st >= 0 else set(),
            "receiver": {(self._types[rt], int(self._recv_i[tx_idx]))} if rt >= 0 else set(),
        }

    def __contains__(self, tx_idx):
        return self.get(tx_idx) is not None

    def __len__(self):
        return len(self._send_t)


def build_side_index(hetero_data: HeteroData):
    """Map each event row to its first-parent ("sender") and second-parent ("receiver") rows."""
    compact = _try_build_compact_side_index(hetero_data)
    if compact is not None:
        return compact
    side_index = defaultdict(lambda: {"sender": set(), "receiver": set()})
    for src_type, relation, dst_type in hetero_data.edge_types:
        if src_type != "transaction" or not relation.startswith("f2p_"):
            continue
        if "from_" in relation:
            side = "sender"
        elif "to_" in relation:
            side = "receiver"
        else:
            continue
        if "edge_index" not in hetero_data[(src_type, relation, dst_type)]:
            continue
        edge_index = hetero_data[(src_type, relation, dst_type)].edge_index
        for src_idx, dst_idx in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            side_index[src_idx][side].add((dst_type, dst_idx))
    return dict(side_index)


def _try_build_compact_side_index(hetero_data: HeteroData):
    """Return the array-backed index, or None when an event has several parents on one side."""
    n = int(hetero_data["transaction"].num_nodes)
    types, tcode = [], {}
    send_t = np.full(n, -1, dtype=np.int8); send_i = np.full(n, -1, dtype=np.int64)
    recv_t = np.full(n, -1, dtype=np.int8); recv_i = np.full(n, -1, dtype=np.int64)
    for src_type, relation, dst_type in hetero_data.edge_types:
        if src_type != "transaction" or not relation.startswith("f2p_"):
            continue
        if "from_" in relation:
            at, ai = send_t, send_i
        elif "to_" in relation:
            at, ai = recv_t, recv_i
        else:
            continue
        if "edge_index" not in hetero_data[(src_type, relation, dst_type)]:
            continue
        if dst_type not in tcode:
            tcode[dst_type] = len(types); types.append(dst_type)
        c = tcode[dst_type]
        ei = hetero_data[(src_type, relation, dst_type)].edge_index
        src = ei[0].cpu().numpy(); dst = ei[1].cpu().numpy()
        # an event that appears twice on one side has several parents there
        if np.any(at[src] >= 0):
            return None
        at[src] = c; ai[src] = dst
    return _CompactSideIndex(n, types, send_t, send_i, recv_t, recv_i)


def build_account_flow_index(hetero_data: HeteroData):
    """Inverse of build_side_index: the event rows of each parent row.

    Returns {"incoming": {(type, idx): {event_idx, ...}}, "outgoing": {...}}, where "outgoing"
    holds the events in which the row is the first parent and "incoming" those in which it is
    the second parent. The profile branch reads the union of the two.
    """
    flow = {"incoming": defaultdict(set), "outgoing": defaultdict(set)}
    for src_type, relation, dst_type in hetero_data.edge_types:
        if src_type != "transaction" or not relation.startswith("f2p_"):
            continue
        if "from_" in relation:          # tx -> its sender account: outgoing for that account
            direction = "outgoing"
        elif "to_" in relation:          # tx -> its receiver account: incoming for that account
            direction = "incoming"
        else:
            continue
        if "edge_index" not in hetero_data[(src_type, relation, dst_type)]:
            continue
        edge_index = hetero_data[(src_type, relation, dst_type)].edge_index
        for tx_idx, acct_idx in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            flow[direction][(dst_type, acct_idx)].add(tx_idx)
    return {"incoming": dict(flow["incoming"]), "outgoing": dict(flow["outgoing"])}


def build_profile_history_flow_index(
    hetero_data: HeteroData, history_node_type: str, entity_type: str = "profile"
) -> dict:
    """History rows of each entity row, for tasks whose history lives in a separate table.

    The rows of ``history_node_type`` are attached to the entity through that table's own
    foreign key. The result has the shape of build_account_flow_index, with every row under
    "outgoing", so gather_profile_history reads both kinds of history the same way.
    """
    flow = {"incoming": {}, "outgoing": defaultdict(set)}
    for src_type, relation, dst_type in hetero_data.edge_types:
        if src_type != history_node_type or dst_type != entity_type:
            continue
        if "edge_index" not in hetero_data[(src_type, relation, dst_type)]:
            continue
        edge_index = hetero_data[(src_type, relation, dst_type)].edge_index
        for row_idx, profile_idx in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            flow["outgoing"][(entity_type, profile_idx)].add(row_idx)
    return {"incoming": {}, "outgoing": dict(flow["outgoing"])}


def gather_profile_history(
    account_flow: dict,
    data: "HeteroData",
    account_node: tuple,
    seed_time: float,
    M: int = PROFILE_M,
    time_node_type: str = "transaction",
) -> List[int]:
    """Gather the M most recent transactions for an account before seed_time.
    
    Combines both incoming and outgoing transactions for the account, filters
    by time < seed_time, sorts by recency, and returns up to M transaction indices.
    
    Args:
        account_flow: {"incoming": {(type, idx): {tx_idx, ...}}, "outgoing": {...}}
        data: HeteroData with transaction times
        account_node: (account_type, account_idx) tuple
        seed_time: timestamp of the seed transaction
        M: maximum number of historical transactions to return
        
    Returns:
        List of transaction indices (up to M), sorted by recency (most recent first).
        Padded with -1 if fewer than M transactions exist.
    """
    # Gather all transactions involving this account (both directions)
    incoming_txs = account_flow["incoming"].get(account_node, set())
    outgoing_txs = account_flow["outgoing"].get(account_node, set())
    all_txs = incoming_txs | outgoing_txs
    
    # Keep the rows strictly before the seed time. time_node_type is the table the rows live
    # in: the seed table by default, the history table for entity-level tasks.
    tx_times = []
    for tx_idx in all_txs:
        if hasattr(data[time_node_type], "time"):
            tx_time = data[time_node_type].time[tx_idx].item()
            if tx_time < seed_time:
                tx_times.append((tx_idx, tx_time))
        else:
            # No time attribute - include all
            tx_times.append((tx_idx, 0.0))
    
    # Sort by time descending (most recent first)
    tx_times.sort(key=lambda x: -x[1])
    
    # Take top M and extract indices
    result = [tx_idx for tx_idx, _ in tx_times[:M]]
    
    # Pad with -1 if fewer than M
    while len(result) < M:
        result.append(-1)
    
    return result


def init_worker_globals(adj, all_nodes, side_index, static_nodes, account_flow=None,
                        profile_history_flow=None, profile_history_node_type=None, data=None):
    global GLOBAL_ADJ, GLOBAL_ALL_NODES, GLOBAL_SIDE_INDEX, GLOBAL_STATIC_NODES
    global GLOBAL_ACCOUNT_FLOW, GLOBAL_PROFILE_HISTORY_FLOW, PROFILE_HISTORY_NODE_TYPE
    global GLOBAL_DATA
    GLOBAL_ADJ = adj
    GLOBAL_ALL_NODES = all_nodes
    GLOBAL_SIDE_INDEX = side_index
    GLOBAL_STATIC_NODES = static_nodes
    GLOBAL_ACCOUNT_FLOW = account_flow
    GLOBAL_PROFILE_HISTORY_FLOW = profile_history_flow
    PROFILE_HISTORY_NODE_TYPE = profile_history_node_type
    GLOBAL_DATA = data


def _stable_seed(
    seed_node_type, seed_node_idx, seed_time, K, strategy, sampling_seed
):
    """Return a process-independent seed (unlike Python's randomized hash())."""
    payload = (
        f"{seed_node_type}\0{seed_node_idx}\0"
        f"{float(seed_time).hex()}\0{K}\0{strategy}\0{sampling_seed}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _is_not_after_seed(data, node_type, node_idx, seed_time):
    if not hasattr(data[node_type], "time"):
        return True
    return data[node_type].time[node_idx].item() <= seed_time


def _relative_time_days(data, node_type, node_idx, seed_time):
    if not hasattr(data[node_type], "time"):
        return 0.0
    return (seed_time - data[node_type].time[node_idx].item()) / (60 * 60 * 24)



def gather_1_and_2_hop_with_seed_time(
    adjacency: Dict[str, List[set]],
    data: HeteroData,
    node_type: str,
    node_idx: int,
    seed_time: float,
    max_1hop_threshold: int = 5000,
    max_2hop_threshold: int = 1000,
    rng=None,
) -> List[Tuple[str, int, int, float, Optional[set]]]:
    """
    Gather 1-hop and 2-hop neighbors with time condition.

    Returns:
        neighbors_with_time: List of tuples:
            (nbr_t, nbr_i, hop, relative_time_days, None) for 1-hop
            (nbr_t, nbr_i, hop, relative_time_days, connecting_1hop_tuple) for 2-hop
    """
    # Gather 1-hop neighbors satisfying the time condition
    rng = rng or random
    n1_full = sorted(adjacency[node_type][node_idx])
    if len(n1_full) > max_1hop_threshold:
        n1_full = rng.sample(n1_full, max_1hop_threshold)
        
    n1 = set()
    for (nbr_t, nbr_i) in n1_full:
        if hasattr(data[nbr_t], "time"):
            if data[nbr_t].time[nbr_i] <= seed_time:
                n1.add((nbr_t, nbr_i))
        else:
            n1.add((nbr_t, nbr_i))

    # Gather 2-hop neighbors satisfying the time condition
    n2 = defaultdict(set)  # Map 2-hop neighbor to set of connecting 1-hop neighbors
    for (nbr_t, nbr_i) in sorted(n1):
        nbr2_full = sorted(adjacency[nbr_t][nbr_i])
        if (
            max_2hop_threshold is not None
            and len(nbr2_full) > max_2hop_threshold
        ):
            nbr2_full = rng.sample(nbr2_full, max_2hop_threshold)
            
        for (nbr2_t, nbr2_i) in nbr2_full:
            # Skip if we loop back to the original node
            if (nbr2_t, nbr2_i) == (node_type, node_idx):
                continue
            if hasattr(data[nbr2_t], "time"):
                if data[nbr2_t].time[nbr2_i] <= seed_time:
                    n2[(nbr2_t, nbr2_i)].add((nbr_t, nbr_i))
            else:
                n2[(nbr2_t, nbr2_i)].add((nbr_t, nbr_i))

    # Remove overlaps: ensure 2-hop neighbors are not already in 1-hop
    n2 = {k: v for k, v in n2.items() if k not in n1}

    neighbors_with_time = []

    # Process 1-hop neighbors with hop distance 1
    for (nbr_t, nbr_i) in sorted(n1):
        if hasattr(data[nbr_t], "time"):
            nbr_time = data[nbr_t].time[nbr_i].item()
            relative_time_days = (seed_time - nbr_time) / (60 * 60 * 24)
        else:
            relative_time_days = 0  # no time entities
        # Append tuple with hop level 1 and no connecting 1-hop neighbor
        neighbors_with_time.append((nbr_t, nbr_i, 1, relative_time_days, None))

    # Process 2-hop neighbors with hop distance 2
    for (nbr2_t, nbr2_i), connecting_1hops in sorted(n2.items()):
        if hasattr(data[nbr2_t], "time"):
            nbr2_time = data[nbr2_t].time[nbr2_i].item()
            relative_time_days = (seed_time - nbr2_time) / (60 * 60 * 24)
        else:
            relative_time_days = 0  # no time entities
        # If multiple connecting 1-hop neighbors, we will handle in sampling
        neighbors_with_time.append((nbr2_t, nbr2_i, 2, relative_time_days, connecting_1hops))

    return neighbors_with_time


def gather_sided_with_seed_time(
    adjacency: Dict[str, List[set]],
    side_index,
    data: HeteroData,
    tx_idx: int,
    seed_time: float,
    num_hops: int,
    rng,
    max_neighbors_per_expansion: int = 1000,
    max_hop3_candidates_per_side: int = 5000,
):
    """
    Gather the time-respecting neighborhood of an event row separately for each of its two
    sides: the parent (hop 1), the parent's other events (hop 2) and, with num_hops=3, the
    counterparties of those events (hop 3).

    Nodes are deduplicated by identity within a side. A node reachable from both
    sides remains tagged on both sides here; `_dedupe_sided_pools` assigns it to
    exactly one side before sampling, so unique selection never duplicates it.
    """
    if num_hops not in (2, 3):
        raise ValueError(f"num_hops must be 2 or 3, got {num_hops}")

    result = []
    tx_sides = side_index.get(tx_idx, {"sender": set(), "receiver": set()})
    for side in ("sender", "receiver"):
        seen = {("transaction", tx_idx)}
        frontier = []
        candidates = {}

        for node in sorted(tx_sides.get(side, ())):
            if node in seen or not _is_not_after_seed(data, node[0], node[1], seed_time):
                continue
            seen.add(node)
            frontier.append(node)
            candidates[node] = (
                node[0], node[1], 1,
                _relative_time_days(data, node[0], node[1], seed_time),
                side,
            )

        for hop in range(2, num_hops + 1):
            next_frontier = []
            hop3_count = 0
            frontier_order = sorted(frontier)
            if hop == 3:
                rng.shuffle(frontier_order)
            for current_type, current_idx in frontier_order:
                expanded = sorted(adjacency[current_type][current_idx])
                if len(expanded) > max_neighbors_per_expansion:
                    expanded = rng.sample(expanded, max_neighbors_per_expansion)
                    expanded.sort()
                elif hop == 3:
                    rng.shuffle(expanded)
                for nbr_type, nbr_idx in expanded:
                    allowed_types = {"transaction"} if hop == 2 else {"profile", "merchant"}
                    if nbr_type not in allowed_types:
                        continue
                    node = (nbr_type, nbr_idx)
                    if node in seen:
                        continue
                    if not _is_not_after_seed(data, nbr_type, nbr_idx, seed_time):
                        continue
                    seen.add(node)
                    next_frontier.append(node)
                    candidates[node] = (
                        nbr_type, nbr_idx, hop,
                        _relative_time_days(data, nbr_type, nbr_idx, seed_time),
                        side,
                    )
                    if hop == 3:
                        hop3_count += 1
                        if hop3_count >= max_hop3_candidates_per_side:
                            break
                if hop == 3 and hop3_count >= max_hop3_candidates_per_side:
                    break
            frontier = next_frontier

        result.extend(candidates[node] for node in sorted(candidates))

    return result


def _dedupe_sided_pools(candidates, send_quota, recv_quota):
    """
    Produce disjoint sender/receiver pools.

    Within-side duplicates have already collapsed to their shortest hop. For a
    cross-side duplicate, the shorter path wins; equal-hop ties go to the side
    currently furthest below its quota (sender wins an exact tie).
    """
    pools = {"sender": {}, "receiver": {}}
    for candidate in candidates:
        pools[candidate[4]][(candidate[0], candidate[1])] = candidate

    sender_only = {
        key: value for key, value in pools["sender"].items()
        if key not in pools["receiver"]
    }
    receiver_only = {
        key: value for key, value in pools["receiver"].items()
        if key not in pools["sender"]
    }
    sender = list(sender_only.values())
    receiver = list(receiver_only.values())

    for key in sorted(set(pools["sender"]) & set(pools["receiver"])):
        send_candidate = pools["sender"][key]
        recv_candidate = pools["receiver"][key]
        if send_candidate[2] < recv_candidate[2]:
            sender.append(send_candidate)
        elif recv_candidate[2] < send_candidate[2]:
            receiver.append(recv_candidate)
        else:
            send_fill = len(sender) / max(send_quota, 1)
            recv_fill = len(receiver) / max(recv_quota, 1)
            if send_fill <= recv_fill:
                sender.append(send_candidate)
            else:
                receiver.append(recv_candidate)

    key_fn = lambda item: (item[0], item[1], item[2], item[3])
    return sorted(sender, key=key_fn), sorted(receiver, key=key_fn)


def _take_without_replacement(candidates, count, rng):
    if count <= 0:
        return [], list(candidates)
    if len(candidates) <= count:
        return list(candidates), []
    chosen_indices = set(rng.sample(range(len(candidates)), count))
    chosen = [value for idx, value in enumerate(candidates) if idx in chosen_indices]
    remaining = [value for idx, value in enumerate(candidates) if idx not in chosen_indices]
    return chosen, remaining


def _sample_sided(candidates, K_minus_1, rng):
    send_quota = K_minus_1 - K_minus_1 // 2
    recv_quota = K_minus_1 // 2
    sender, receiver = _dedupe_sided_pools(candidates, send_quota, recv_quota)

    send_chosen, send_remaining = _take_without_replacement(sender, send_quota, rng)
    recv_chosen, recv_remaining = _take_without_replacement(receiver, recv_quota, rng)

    # A short side first borrows unused unique candidates from the opposite side.
    send_deficit = send_quota - len(send_chosen)
    recv_deficit = recv_quota - len(recv_chosen)
    borrowed_for_sender, recv_remaining = _take_without_replacement(
        recv_remaining, send_deficit, rng
    )
    borrowed_for_receiver, send_remaining = _take_without_replacement(
        send_remaining, recv_deficit, rng
    )
    chosen = send_chosen + recv_chosen + borrowed_for_sender + borrowed_for_receiver

    return chosen


def _sample_sided_recent(candidates, K_minus_1, rng):
    """Same sided candidate pool and sender/receiver quotas as `_sample_sided`,
    but fill each side's quota with the most temporally-recent candidates instead
    of a random draw (`recent+sided_*`). `rng` is unused; kept for signature
    parity with `_sample_sided`."""
    send_quota = K_minus_1 - K_minus_1 // 2
    recv_quota = K_minus_1 // 2
    sender, receiver = _dedupe_sided_pools(candidates, send_quota, recv_quota)

    # Ascending relative_time_days == most recent first; hop/type/idx break ties.
    recency_key = lambda item: (item[3], item[2], item[0], item[1])
    sender.sort(key=recency_key)
    receiver.sort(key=recency_key)

    send_chosen, send_remaining = sender[:send_quota], sender[send_quota:]
    recv_chosen, recv_remaining = receiver[:recv_quota], receiver[recv_quota:]

    # A short side borrows the most-recent unused candidates from the other side.
    send_deficit = send_quota - len(send_chosen)
    recv_deficit = recv_quota - len(recv_chosen)
    borrowed_for_sender = recv_remaining[:send_deficit]
    recv_remaining = recv_remaining[send_deficit:]
    borrowed_for_receiver = send_remaining[:recv_deficit]

    return send_chosen + recv_chosen + borrowed_for_sender + borrowed_for_receiver


def gather_counterparties(adjacency, side_index, data, tx_idx, seed_time):
    """Group the earlier events of the seed's two parents by their counterparty.

    For a seed event between parents A and B, walk the events of A and of B that are not after
    the seed and group them by the row at their other end, the counterparty. A counterparty
    reached from both parents is assigned to the side that reaches it first.

    Returns:
        sender_accounts:   list of (type, idx), the seed's first parent
        receiver_accounts: list of (type, idx), the seed's second parent
        counterparty_info: list of (counterparty (type, idx), events, side), where events is
            the list of (type, idx, time) of every event between that parent and the counterparty.
    """
    tx_sides = side_index.get(tx_idx, {"sender": set(), "receiver": set()})
    sender_accounts = sorted(tx_sides.get("sender", set()))
    receiver_accounts = sorted(tx_sides.get("receiver", set()))

    counterparty_info = []           # [(counterparty, txs_list, side), ...]
    cp_lookup = {}                   # counterparty -> index into counterparty_info

    for accounts, side in ((sender_accounts, "sender"), (receiver_accounts, "receiver")):
        for (acc_type, acc_idx) in accounts:
            for (nbr_type, nbr_idx) in sorted(adjacency[acc_type][acc_idx]):
                if nbr_type != "transaction" or nbr_idx == tx_idx:
                    continue
                if not _is_not_after_seed(data, nbr_type, nbr_idx, seed_time):
                    continue
                tx_time = data["transaction"].time[nbr_idx].item()
                for (other_type, other_idx) in sorted(adjacency[nbr_type][nbr_idx]):
                    if other_type not in ("profile", "merchant"):
                        continue
                    if (other_type, other_idx) == (acc_type, acc_idx):
                        continue
                    counterparty = (other_type, other_idx)
                    if counterparty in cp_lookup:
                        counterparty_info[cp_lookup[counterparty]][1].append(
                            (nbr_type, nbr_idx, tx_time)
                        )
                    else:
                        cp_lookup[counterparty] = len(counterparty_info)
                        counterparty_info.append(
                            (counterparty, [(nbr_type, nbr_idx, tx_time)], side)
                        )

    return sender_accounts, receiver_accounts, counterparty_info


def _sample_bounded(sender_accounts, receiver_accounts, counterparty_info,
                    K_minus_1, data, seed_time):
    """Recency ranking with side balancing and the counterparty bound.

    Token layout (the caller prepends the seed):
      * hop 1: the seed's two parents;
      * then one pair per counterparty: the counterparty row (hop 3) and the most recent event
        between it and the parent (hop 2). Counterparties are ranked by the time of that event,
        most recent first, separately on each side. The two sides are interleaved, so each side
        receives half of the budget and a short side passes its unused slots to the other.

    Each token carries a group id. A parent is a group of its own, and a counterparty shares
    its group with its event, so the model can pool the pair into one token.

    Returns (tokens, groups); a token is (type, idx, hop, relative_time_days, None).
    """
    chosen, groups = [], []
    seen = set()
    group_id = 1  # group 0 is the seed

    for accounts in (sender_accounts, receiver_accounts):
        for node in accounts:
            if len(chosen) >= K_minus_1:
                break
            if node in seen:
                continue
            seen.add(node)
            rel = _relative_time_days(data, node[0], node[1], seed_time)
            chosen.append((node[0], node[1], 1, rel, None))
            groups.append(group_id)
            group_id += 1

    # One representative per counterparty: its most recent event with the parent.
    ranked = {"sender": [], "receiver": []}
    for (counterparty, events, side) in counterparty_info:
        latest = max(events, key=lambda event: event[2])  # the first one on ties
        ranked[side].append((counterparty, latest))
    for side in ("sender", "receiver"):
        ranked[side].sort(key=lambda item: item[1][2], reverse=True)

    senders, receivers = ranked["sender"], ranked["receiver"]
    order = []
    for rank in range(max(len(senders), len(receivers))):
        if rank < len(senders):
            order.append(senders[rank])
        if rank < len(receivers):
            order.append(receivers[rank])

    for (counterparty, event) in order:
        if len(chosen) >= K_minus_1:
            break
        if counterparty not in seen:
            seen.add(counterparty)
            rel = _relative_time_days(data, counterparty[0], counterparty[1], seed_time)
            chosen.append((counterparty[0], counterparty[1], 3, rel, None))
            groups.append(group_id)
        event_node = (event[0], event[1])
        if event_node not in seen and len(chosen) < K_minus_1:
            seen.add(event_node)
            rel = _relative_time_days(data, event[0], event[1], seed_time)
            chosen.append((event[0], event[1], 2, rel, None))
            groups.append(group_id)
        group_id += 1

    return chosen[:K_minus_1], groups[:K_minus_1]


def _append_unique_static_fallback(chosen_neighbors, count, seed_node, rng,
                                   seed_time=None, data=None):
    """Pad a short context with distinct random rows of tables without a time column."""
    if count <= 0:
        return
    selected = {(item[0], item[1]) for item in chosen_neighbors}
    selected.add(seed_node)
    # |static| - |static & selected| >= |static| - |selected|. When this lower bound already
    # covers `count`, the exact count (a scan over all static rows) is not needed.
    available_count = len(GLOBAL_STATIC_NODES) - len(selected)
    if available_count < count:
        available_count = len(GLOBAL_STATIC_NODES) - sum(
            node in selected for node in GLOBAL_STATIC_NODES
        )
    if available_count < count and seed_time is not None and data is not None:
        # Too few rows without a time column: pad with random rows that are not after the
        # seed instead, which are just as unrelated to it and never come from the future.
        max_tries = 1000 * count + 10000
        tries = 0
        while count > 0:
            tries += 1
            if tries > max_tries:
                raise RuntimeError(
                    f"Need {count} more unique fallback nodes not after the seed; gave up "
                    f"after {max_tries} draws"
                )
            node = GLOBAL_ALL_NODES[rng.randrange(len(GLOBAL_ALL_NODES))]
            if node in selected or not _is_not_after_seed(data, node[0], node[1], seed_time):
                continue
            selected.add(node)
            chosen_neighbors.append(
                (node[0], node[1], 3, _relative_time_days(data, node[0], node[1], seed_time), None)
            )
            count -= 1
        return
    if available_count < count:
        raise RuntimeError(
            f"Need {count} unique fallback nodes, only {available_count} available"
        )
    while count > 0:
        node = GLOBAL_STATIC_NODES[rng.randrange(len(GLOBAL_STATIC_NODES))]
        if node in selected:
            continue
        selected.add(node)
        chosen_neighbors.append((node[0], node[1], 3, 0.0, None))
        count -= 1



def _process_one_seed(args):
    """Worker: build the K tokens of one seed (row and time) and the edges among them."""
    K, seed_node_type, seed_node_idx, seed_time, seed_val, strategy = args
    data = GLOBAL_DATA
    strategy = _base_token_strategy(strategy)
    rng = random.Random(seed_val)
    K_minus_1 = K - 1
    chosen_groups = None  # only the bounded construction groups its tokens

    if strategy in ("random_2hop", "recent_2hop"):
        combined_neighbors = gather_1_and_2_hop_with_seed_time(
            GLOBAL_ADJ,
            data,
            seed_node_type,
            seed_node_idx,
            seed_time,
            max_2hop_threshold=None if strategy == "recent_2hop" else 1000,
            rng=rng,
        )
        if strategy == "random_2hop":
            if len(combined_neighbors) >= K_minus_1:
                chosen_neighbors = rng.sample(combined_neighbors, K_minus_1)
            elif combined_neighbors:
                chosen_neighbors = list(combined_neighbors)
            else:
                chosen_neighbors = []
        else:
            # most recent first; hop, type and index break ties
            combined_neighbors.sort(
                key=lambda item: (item[3], item[2], item[0], item[1])
            )
            chosen_neighbors = combined_neighbors[:K_minus_1]
    elif strategy in BOUNDED_SAMPLE_STRATEGIES:
        sender_accounts, receiver_accounts, counterparty_info = gather_counterparties(
            GLOBAL_ADJ, GLOBAL_SIDE_INDEX, data, seed_node_idx, seed_time
        )
        chosen_neighbors, chosen_groups = _sample_bounded(
            sender_accounts, receiver_accounts, counterparty_info,
            K_minus_1, data, seed_time,
        )
    else:
        num_hops = 2 if strategy.endswith("_2hop") else 3
        sided_candidates = gather_sided_with_seed_time(
            GLOBAL_ADJ,
            GLOBAL_SIDE_INDEX,
            data,
            seed_node_idx,
            seed_time,
            num_hops,
            rng,
        )
        if strategy.startswith("recent+sided"):
            chosen_sided = _sample_sided_recent(sided_candidates, K_minus_1, rng)
        else:
            chosen_sided = _sample_sided(sided_candidates, K_minus_1, rng)
        chosen_neighbors = [
            (node_type, node_idx, hop, rel_time, None)
            for node_type, node_idx, hop, rel_time, _side in chosen_sided
        ]

    # Fill a short context with padding rows (never from the future, never a duplicate).
    n_real = len(chosen_neighbors)
    if n_real < K_minus_1:
        _append_unique_static_fallback(
            chosen_neighbors,
            K_minus_1 - n_real,
            (seed_node_type, seed_node_idx),
            rng,
            seed_time=seed_time,
            data=data,
        )
    n_fallback = len(chosen_neighbors) - n_real

    # Group ids aligned with the tokens: the seed is group 0 and all padding rows share one group.
    if chosen_groups is not None:
        pad_group = (max(chosen_groups) + 1) if chosen_groups else 1
        final_groups = [0] + list(chosen_groups) + [pad_group] * n_fallback
    else:
        final_groups = [0] * (1 + len(chosen_neighbors))

    seed_token = (seed_node_type, seed_node_idx, 0, 0.0, 0)
    final_tokens = [seed_token] + list(chosen_neighbors)

    # randomize the order, keeping the seed first
    if len(final_tokens) > 1:
        perm = list(range(1, len(final_tokens)))
        rng.shuffle(perm)
        perm = [0] + perm
        final_tokens = [final_tokens[p] for p in perm]
        final_groups = [final_groups[p] for p in perm]

    # edges of the graph among these K rows, for the positional encoder
    local_map = {}
    for j, (t_str, i, hop, t_val, linked_nodes) in enumerate(final_tokens):
        local_map[(t_str, i)] = j

    edges = []
    for j_src, (t_str, i, hop, t_val, linked_nodes) in enumerate(final_tokens):
        for (nbr_t, nbr_i) in GLOBAL_ADJ[t_str][i]:
            if (nbr_t, nbr_i) in local_map:
                j_dst = local_map[(nbr_t, nbr_i)]
                edges.append((j_src, j_dst))

    if len(edges) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int32)
    else:
        arr = np.array(edges, dtype=np.int32)
        edge_index = arr.T  # shape [2, E]

    return seed_node_type, seed_node_idx, final_tokens, edge_index, final_groups


def _process_one_seed_with_profile(args):
    """As _process_one_seed, plus the 2M history rows that the profile branch attends to."""
    K, seed_node_type, seed_node_idx, seed_time, seed_val, strategy = args
    data = GLOBAL_DATA

    base_result = _process_one_seed(args)

    seed_sides = GLOBAL_SIDE_INDEX.get(seed_node_idx, {"sender": set(), "receiver": set()})
    sender_accounts = list(seed_sides["sender"])
    receiver_accounts = list(seed_sides["receiver"])
    # an event has exactly one parent on each side
    sender_account = sender_accounts[0] if sender_accounts else None
    receiver_account = receiver_accounts[0] if receiver_accounts else None

    if PROFILE_HISTORY_NODE_TYPE is not None:
        # Entity-level task: the only subject is the entity (the first parent), and its rows
        # in the history table receive the whole budget of 2M.
        if sender_account is not None:
            sender_history = gather_profile_history(
                GLOBAL_PROFILE_HISTORY_FLOW, data, sender_account, seed_time,
                2 * PROFILE_M, time_node_type=PROFILE_HISTORY_NODE_TYPE,
            )
        else:
            sender_history = [-1] * (2 * PROFILE_M)
        return base_result + (sender_history,)

    # Interaction-level task: the M most recent earlier events of each parent.
    if sender_account is not None:
        sender_history = gather_profile_history(
            GLOBAL_ACCOUNT_FLOW, data, sender_account, seed_time, PROFILE_M
        )
    else:
        sender_history = [-1] * PROFILE_M

    if receiver_account is not None:
        receiver_history = gather_profile_history(
            GLOBAL_ACCOUNT_FLOW, data, receiver_account, seed_time, PROFILE_M
        )
    else:
        receiver_history = [-1] * PROFILE_M

    return base_result + (sender_history + receiver_history,)


def local_nodes_hetero(
    data: HeteroData,
    K: int,
    table_input_nodes: tuple,
    table_input_time: torch.Tensor,
    undirected: bool = True,
    num_workers: int = None,
    strategy: str = "random_2hop",
    sampling_seed: int = 0,
):
    """
    Build the K tokens of every seed in `table_input_nodes[1]`, in parallel.

    Returns one result per seed row, in input order. Results are kept per row and not per node
    id, because on entity-level tasks the same entity is a seed at several timestamps and each
    of those seeds has its own tokens.
    """
    global GLOBAL_ADJ, GLOBAL_ALL_NODES, GLOBAL_SIDE_INDEX, GLOBAL_STATIC_NODES
    global GLOBAL_ACCOUNT_FLOW, GLOBAL_PROFILE_HISTORY_FLOW

    if strategy not in SUPPORTED_SAMPLE_STRATEGIES:
        raise ValueError(
            f"Unknown sample strategy {strategy!r}; "
            f"expected one of {sorted(SUPPORTED_SAMPLE_STRATEGIES)}"
        )
    is_profile = strategy in PROFILE_SAMPLE_STRATEGIES

    # 1) adjacency, built once
    if GLOBAL_ADJ is None:
        GLOBAL_ADJ = build_adjacency_hetero(data, undirected=undirected)
    adjacency = GLOBAL_ADJ

    # 2) all rows, and the rows of tables without a time column (the padding pool)
    if GLOBAL_ALL_NODES is None:
        all_nodes_all_types = []
        for nt in data.node_types:
            for i in range(data[nt].num_nodes):
                all_nodes_all_types.append((nt, i))
        GLOBAL_ALL_NODES = all_nodes_all_types
    all_nodes_all_types = GLOBAL_ALL_NODES
    if GLOBAL_STATIC_NODES is None:
        GLOBAL_STATIC_NODES = [
            (nt, i)
            for nt in data.node_types
            if not hasattr(data[nt], "time")
            for i in range(data[nt].num_nodes)
        ]
    static_nodes = GLOBAL_STATIC_NODES

    # 3) the two sides of each event row: needed by every construction that tells the parents
    #    apart, and by the profile branch to find the two parents
    if is_profile or _base_token_strategy(strategy) not in ("random_2hop", "recent_2hop"):
        if GLOBAL_SIDE_INDEX is None:
            GLOBAL_SIDE_INDEX = build_side_index(data)
        side_index = GLOBAL_SIDE_INDEX
    else:
        side_index = None

    # 4) history lookups of the profile branch
    account_flow = None
    profile_history_flow = None
    if is_profile:
        if GLOBAL_ACCOUNT_FLOW is None:
            GLOBAL_ACCOUNT_FLOW = build_account_flow_index(data)
        account_flow = GLOBAL_ACCOUNT_FLOW
        if PROFILE_HISTORY_NODE_TYPE is not None:
            if GLOBAL_PROFILE_HISTORY_FLOW is None:
                GLOBAL_PROFILE_HISTORY_FLOW = build_profile_history_flow_index(
                    data, PROFILE_HISTORY_NODE_TYPE, "profile"
                )
            profile_history_flow = GLOBAL_PROFILE_HISTORY_FLOW

    seed_node_type, seed_node_idxs = table_input_nodes
    assert len(seed_node_idxs) == len(table_input_time), "Mismatch in seed_node_idxs vs table_input_time"

    tasks = []
    for i, node_idx_t in enumerate(seed_node_idxs):
        node_idx = node_idx_t.item()
        seed_t = table_input_time[i].item()
        seed_val = _stable_seed(
            seed_node_type, node_idx, seed_t, K, _base_token_strategy(strategy), sampling_seed
        )
        tasks.append((K, seed_node_type, node_idx, seed_t, seed_val, strategy))

    if num_workers is None:
        from multiprocessing import cpu_count
        num_workers = max(1, min(max(1, cpu_count() - 20), len(tasks)))

    # "spawn" and not "fork": the trainer has already initialized CUDA, and a forked worker
    # that inherits that state can deadlock. The graph reaches each worker once, through the
    # pool initializer, and not once per seed.
    worker_fn = _process_one_seed_with_profile if is_profile else _process_one_seed
    with mp.get_context("spawn").Pool(
        processes=num_workers,
        initializer=init_worker_globals,
        initargs=(adjacency, all_nodes_all_types, side_index, static_nodes, account_flow,
                  profile_history_flow, PROFILE_HISTORY_NODE_TYPE, data)
    ) as pool:
        results = pool.map(worker_fn, tasks)

    return results


def release_sampling_globals():
    """Free the sampler's adjacency and index structures once every split's token cache is in RAM.

    They are only needed for precompute, but they stay resident in the main process (tens of GB on
    rel-avito), and every DataLoader worker forked afterwards would inherit and gradually copy them.
    """
    import gc
    g = globals()
    freed = [n for n in ("GLOBAL_ACCOUNT_FLOW", "GLOBAL_ADJ", "GLOBAL_ALL_NODES", "GLOBAL_DATA", "GLOBAL_PROFILE_HISTORY_FLOW", "GLOBAL_SIDE_INDEX", "GLOBAL_STATIC_NODES") if g.get(n) is not None]
    for n in freed:
        g[n] = None
    gc.collect()
    if freed:
        print(f"[sampler] released {', '.join(freed)} after precompute", flush=True)



class RelGTTokens(Dataset):
    """Token sets of one split: K tokens per seed, precomputed once and cached in HDF5."""

    def __init__(
        self,
        data,
        task,
        K: int,
        split: str = "train",
        undirected: bool = True,
        num_workers: int = None,
        precompute: bool = True,
        precomputed_dir: str = None,
        train_stage: str = "finetune",
        sample_strategy: str = "random_2hop",
        sampling_seed: int = 0,
    ):
        super().__init__()
        if sample_strategy not in SUPPORTED_SAMPLE_STRATEGIES:
            raise ValueError(
                f"Unknown sample strategy {sample_strategy!r}; "
                f"expected one of {sorted(SUPPORTED_SAMPLE_STRATEGIES)}"
            )
        self.data = data
        self.task = task
        self.split = split
        self.K = K
        self.sample_strategy = sample_strategy
        # the counterparty bound stores a group id per token
        self.is_bounded = sample_strategy in BOUNDED_SAMPLE_STRATEGIES
        # profile constructions store the history rows of the profile branch
        self.is_profile = sample_strategy in PROFILE_SAMPLE_STRATEGIES
        self.sampling_seed = sampling_seed
        self.undirected = undirected
        self.num_workers = num_workers
        self.precompute = precompute
        self.precomputed_dir = precomputed_dir

        # Retrieve the table and the seeds/targets
        self.table = self.task.get_table(split=self.split)
        self.table_input = get_node_train_table_input(self.table, self.task)
        self.node_type, self.node_idxs = self.table_input.nodes
        self.target = self.table_input.target if self.table_input.target is not None else None

        self.time = getattr(self.table_input, "time", None)
        self.transform = getattr(self.table_input, "transform", None)

        # type <-> index mappings
        self.node_types = list(self.data.node_types)
        # The type codes stored in a cache index the node-type list of the process that wrote it,
        # and that order follows the order in which the database tables were loaded, which is
        # not guaranteed to be stable. When a cache for this split exists and stores a
        # permutation of our types, adopt its order so that the codes keep their meaning. The
        # model's type map and the cache fingerprint follow this list; features are looked up
        # by name.
        try:
            _cached_path = self._construct_precomputed_path()
            if os.path.exists(_cached_path):
                with h5py.File(_cached_path, "r") as _hf:
                    _nt = _hf.attrs.get("node_types")
                if _nt is not None:
                    _nt = json.loads(_nt.decode("utf-8") if isinstance(_nt, bytes) else _nt)
                    if sorted(_nt) == sorted(self.node_types) and list(_nt) != self.node_types:
                        print(f"[{self.split}] adopting the cache's node_types order {list(_nt)} "
                              f"(this process built {self.node_types})", flush=True)
                        self.node_types = list(_nt)
        except Exception as _e:
            print(f"[{self.split}] could not read node_types from the existing cache: {_e}", flush=True)
        self.node_type_to_index = {nt: idx for idx, nt in enumerate(self.node_types)}
        self.index_to_node_type = {idx: nt for idx, nt in enumerate(self.node_types)}

        self.max_neighbor_hop = 3

        # Create global index mappings for (type_id, local_id)
        self._create_global_mappings()

        # HDF5 path
        self.precomputed_path = self._construct_precomputed_path()

        self.train_stage = train_stage

        if self.precompute:
            if os.path.exists(self.precomputed_path) and self._verify_h5(self.precomputed_path):
                print(f"[{self.split}] Found valid HDF5 at {self.precomputed_path}")
            else:
                if os.path.exists(self.precomputed_path):
                    if self._is_complete(self.precomputed_path):
                        # A finished cache of another graph or setting: never delete it silently.
                        raise RuntimeError(
                            f"[{self.split}] {self.precomputed_path} is a complete token cache that "
                            f"does not match this run (see the mismatch above). Use another "
                            f"cache directory or remove the file."
                        )
                    print(f"[{self.split}] Removing incomplete HDF5: {self.precomputed_path}")
                    os.remove(self.precomputed_path)
                print(f"[{self.split}] Precomputing neighbor sampling (K={self.K})...")
                self._precompute_sampling()
            # With RELGT_DEFER_LOAD set, the caller precomputes every split first and then
            # loads them with ensure_loaded().
            if not os.environ.get("RELGT_DEFER_LOAD"):
                self._load_h5_into_ram()
            else:
                print(f"[{self.split}] Deferring RAM load (RELGT_DEFER_LOAD set)")
                self._ram_loaded = False

    def ensure_loaded(self):
        """Load HDF5 into RAM if not already loaded (used with RELGT_DEFER_LOAD)."""
        if not getattr(self, '_ram_loaded', True):
            self._load_h5_into_ram()
            self._ram_loaded = True

    @staticmethod
    def _is_complete(path: str) -> bool:
        try:
            with h5py.File(path, "r") as hf:
                return bool(hf.attrs.get("complete", False))
        except Exception:
            return False

    def _verify_h5(self, path: str) -> bool:
        """Check that a cache is readable, complete, and was built for this graph and setting."""
        try:
            with h5py.File(path, 'r') as hf:
                required = {"types", "indices", "hops", "times", "edges", "edges_offsets"}
                if self.is_bounded:
                    required = required | {"groups"}
                if self.is_profile:
                    required = required | {"profile_tx_indices"}
                if not required.issubset(set(hf.keys())):
                    return False
                expected_samples = len(self.node_idxs)
                if expected_samples == 0:
                    return False

                def _text(value):
                    return value.decode("utf-8") if isinstance(value, bytes) else value

                _checks = {
                    "complete": (bool(hf.attrs.get("complete", False)), True),
                    "sample_count": (int(hf.attrs.get("sample_count", -1)), expected_samples),
                    "K": (int(hf.attrs.get("K", -1)), self.K),
                    "sample_strategy": (_text(hf.attrs.get("sample_strategy", "")), self.sample_strategy),
                    "sampling_seed": (int(hf.attrs.get("sampling_seed", -1)), self.sampling_seed),
                    "sampler_schema_version": (
                        int(hf.attrs.get("sampler_schema_version", -1)), SAMPLER_SCHEMA_VERSION),
                    "data_fingerprint": (
                        _text(hf.attrs.get("data_fingerprint", "")), self._data_fingerprint()),
                    # the type codes are only meaningful under the same node-type order
                    "node_types": (
                        json.loads(_text(hf.attrs.get("node_types", "[]"))), list(self.node_types)),
                }
                _bad = {k: v for k, v in _checks.items() if v[0] != v[1]}
                if _bad:
                    print(f"[{self.split}] cache identity mismatch at {path}: "
                          + ", ".join(f"{k} cached={a!r} expected={b!r}" for k, (a, b) in _bad.items()),
                          flush=True)
                    return False
                expected_shape = (expected_samples, self.K)
                per_token = ("types", "indices", "hops", "times") + (("groups",) if self.is_bounded else ())
                if any(hf[name].shape != expected_shape for name in per_token):
                    return False
                if self.is_profile and hf["profile_tx_indices"].shape != (expected_samples, 2 * PROFILE_M):
                    return False
                if hf["edges"].ndim != 2 or hf["edges"].shape[0] != 2:
                    return False
                if hf["edges_offsets"].shape != (expected_samples + 1,):
                    return False
                offsets = hf["edges_offsets"][:]
                if (
                    offsets[0] != 0
                    or offsets[-1] != hf["edges"].shape[1]
                    or np.any(offsets[1:] < offsets[:-1])
                ):
                    return False
            return True
        except Exception:
            return False

    def _load_h5_into_ram(self):
        """Load all HDF5 datasets into RAM for __getitem__."""
        import time as _time
        t0 = _time.time()
        print(f"[{self.split}] Loading HDF5 into RAM...", flush=True)
        with h5py.File(self.precomputed_path, 'r') as hf:
            self._ram_types = hf["types"][:]
            self._ram_indices = hf["indices"][:]
            self._ram_hops = hf["hops"][:]
            self._ram_times = hf["times"][:]
            self._ram_edges = hf["edges"][:]
            self._ram_offsets = hf["edges_offsets"][:]
            if self.is_bounded:
                self._ram_groups = hf["groups"][:]
            if self.is_profile:
                self._ram_profile_tx = hf["profile_tx_indices"][:]
        mb = (self._ram_types.nbytes + self._ram_indices.nbytes +
              self._ram_hops.nbytes + self._ram_times.nbytes +
              self._ram_edges.nbytes + self._ram_offsets.nbytes) / 1e6
        if self.is_bounded:
            mb += self._ram_groups.nbytes / 1e6
        if self.is_profile:
            mb += self._ram_profile_tx.nbytes / 1e6
        print(f"[{self.split}] Loaded {mb:.0f} MB into RAM in {_time.time()-t0:.1f}s", flush=True)

    def _create_global_mappings(self):
        """
        Create a dictionary that maps (type_idx, local_idx) -> global_idx, 
        and the reverse.
        """
        self.type_local_to_global = {}
        self.global_to_type_local = {}
        
        global_index = 0
        for type_idx, node_type in self.index_to_node_type.items():
            if 'x' in self.data[node_type]:
                num_nodes = self.data[node_type]['x'].size(0)
            else:
                num_nodes = self.data[node_type].num_nodes

            for local_idx in range(num_nodes):
                key = (type_idx, local_idx)
                self.type_local_to_global[key] = global_index
                self.global_to_type_local[global_index] = key
                global_index += 1

    def get_global_index(self, type_idxs: List[int], local_idxs: List[int]) -> List[int]:
        """
        Convert each (type_idx, local_idx) to a global ID for downstream usage.
        """
        out = []
        for t_i, l_i in zip(type_idxs, local_idxs):
            out.append(self.type_local_to_global[(t_i, l_i)])
        return out


    def _construct_precomputed_path(self) -> str:
        if not self.precomputed_dir:
            raise ValueError("must provide a 'precomputed_dir' to store expansions.")
        parts = [self.precomputed_dir, self.sample_strategy]
        if self.sampling_seed != 0:
            parts.append(f"sampling_seed_{self.sampling_seed}")
        parts += [str(self.K), f"{self.split}.h5"]
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def _data_fingerprint(self) -> str:
        """Identity of the graph, the seeds and the cache layout that a cache was built for."""
        digest = hashlib.blake2b(digest_size=16)
        digest.update(str(SAMPLER_SCHEMA_VERSION).encode())
        digest.update(str(bool(self.undirected)).encode())
        for node_type in self.node_types:
            digest.update(node_type.encode())
            digest.update(str(self.data[node_type].num_nodes).encode())
        digest.update(self.node_idxs.detach().cpu().numpy().tobytes())
        if self.time is not None:
            digest.update(self.time.detach().cpu().numpy().tobytes())
        if self.is_profile:
            digest.update(f"profile_M{PROFILE_M}".encode())
        return digest.hexdigest()

    def __len__(self):
        return len(self.node_idxs)

    def _create_datasets(self, h5file: h5py.File, total_samples: int) -> dict:
        _chunk_size = min(total_samples, 10000)
        datasets = {
            "types": h5file.create_dataset(
                "types", shape=(total_samples, self.K), dtype='int16',
                chunks=(_chunk_size, self.K)
            ),
            "indices": h5file.create_dataset(
                "indices", shape=(total_samples, self.K), dtype='int32',
                chunks=(_chunk_size, self.K)
            ),
            "hops": h5file.create_dataset(
                "hops", shape=(total_samples, self.K), dtype='int8',
                chunks=(_chunk_size, self.K)
            ),
            "times": h5file.create_dataset(
                "times", shape=(total_samples, self.K), dtype='float32',
                chunks=(_chunk_size, self.K)
            )
        }
        if self.is_bounded:
            datasets["groups"] = h5file.create_dataset(
                "groups", shape=(total_samples, self.K), dtype='int16',
                chunks=(_chunk_size, self.K)
            )
        if self.is_profile:
            # [total_samples, 2*PROFILE_M] row indices into the history table, most recent
            # first: the first parent's rows, then the second parent's; -1 is padding.
            datasets["profile_tx_indices"] = h5file.create_dataset(
                "profile_tx_indices", shape=(total_samples, 2 * PROFILE_M), dtype='int32',
                chunks=(_chunk_size, 2 * PROFILE_M)
            )
        return datasets

    def _precompute_sampling(self):
        """
        Run local_nodes_hetero(...) in chunks and store the tokens in HDF5. Labels are not
        stored; they are read from self.target at runtime.
        """
        total = len(self.node_idxs)
        # Each chunk starts a fresh worker pool, so the peak memory of precompute grows with the
        # chunk size. Lower RELGT_PRECOMPUTE_CHUNK on large graphs if memory is short.
        chunk_size = int(os.environ.get("RELGT_PRECOMPUTE_CHUNK", "10000"))

        # Precompute can use more workers than the DataLoader.
        precompute_workers = int(os.environ.get(
            "RELGT_PRECOMPUTE_WORKERS", self.num_workers or 0
        )) or self.num_workers

        with h5py.File(self.precomputed_path, 'w') as hf:
            hf.attrs["sample_count"] = total
            hf.attrs["K"] = self.K
            hf.attrs["sample_strategy"] = self.sample_strategy
            hf.attrs["sampling_seed"] = self.sampling_seed
            hf.attrs["sampler_schema_version"] = SAMPLER_SCHEMA_VERSION
            # the stored type codes index this list
            hf.attrs["node_types"] = json.dumps(list(self.node_types))
            hf.attrs["data_fingerprint"] = self._data_fingerprint()
            hf.attrs["split"] = self.split
            hf.attrs["complete"] = False
            datasets = self._create_datasets(hf, total)

            # Edges are appended chunk by chunk; only the per-seed offsets stay in memory.
            edges_dset = hf.create_dataset(
                "edges", shape=(2, 0), maxshape=(2, None), dtype="int16",
                chunks=(2, 1 << 16),
            )
            offsets = np.zeros(total + 1, dtype=np.uint64)
            edge_ptr = 0

            with tqdm(total=total, desc=f"Precomputing '{self.split}'", miniters=max(1, total//5)) as pbar:
                for start_idx in range(0, total, chunk_size):
                    end_idx = min(start_idx + chunk_size, total)
                    size_chunk = end_idx - start_idx

                    chunk_node_idxs = self.node_idxs[start_idx:end_idx]
                    chunk_times = None
                    if self.time is not None:
                        chunk_times = self.time[start_idx:end_idx]

                    results = local_nodes_hetero(
                        data=self.data.to("cpu"),
                        K=self.K,
                        table_input_nodes=(self.node_type, chunk_node_idxs),
                        table_input_time=chunk_times,
                        undirected=self.undirected,
                        num_workers=precompute_workers,
                        strategy=self.sample_strategy,
                        sampling_seed=self.sampling_seed,
                    )

                    c_types = np.zeros((size_chunk, self.K), dtype=np.int16)
                    c_indices = np.zeros((size_chunk, self.K), dtype=np.int32)
                    c_hops = np.zeros((size_chunk, self.K), dtype=np.int8)
                    c_times = np.zeros((size_chunk, self.K), dtype=np.float32)
                    if self.is_bounded:
                        c_groups = np.zeros((size_chunk, self.K), dtype=np.int16)
                    if self.is_profile:
                        c_profile_tx = np.full((size_chunk, 2 * PROFILE_M), -1, dtype=np.int32)
                    chunk_edges = []

                    # One result per seed row, in the order of the seeds (see local_nodes_hetero).
                    for i, node_id in enumerate(chunk_node_idxs):
                        result = results[i]
                        assert result[1] == int(node_id), (result[1], int(node_id), i)
                        final_nodes, edge_index, groups = result[2], result[3], result[4]
                        for j, (t_str, nbr_loc_idx, hop, t_val, c1hops) in enumerate(final_nodes):
                            c_types[i, j] = self.node_type_to_index[t_str]
                            c_indices[i, j] = nbr_loc_idx
                            c_hops[i, j] = hop
                            c_times[i, j] = t_val
                        if self.is_bounded:
                            c_groups[i, :len(groups)] = groups
                        if self.is_profile:
                            c_profile_tx[i, :] = result[5]
                        E_i = edge_index.shape[1]
                        offsets[start_idx + i + 1] = offsets[start_idx + i] + E_i
                        if E_i:
                            chunk_edges.append(edge_index)

                    datasets["types"][start_idx:end_idx] = c_types
                    datasets["indices"][start_idx:end_idx] = c_indices
                    datasets["hops"][start_idx:end_idx] = c_hops
                    datasets["times"][start_idx:end_idx] = c_times
                    if self.is_bounded:
                        datasets["groups"][start_idx:end_idx] = c_groups
                    if self.is_profile:
                        datasets["profile_tx_indices"][start_idx:end_idx] = c_profile_tx

                    if chunk_edges:
                        e_cat = np.concatenate(chunk_edges, axis=1)
                        n_new = e_cat.shape[1]
                        edges_dset.resize(edge_ptr + n_new, axis=1)
                        edges_dset[:, edge_ptr:edge_ptr + n_new] = e_cat
                        edge_ptr += n_new
                        del e_cat
                    del chunk_edges

                    pbar.update(size_chunk)

                    del results
                    gc.collect()

            assert int(offsets[-1]) == edge_ptr, (int(offsets[-1]), edge_ptr)
            hf.create_dataset("edges_offsets", data=offsets)
            hf.attrs.modify("complete", True)
            hf.flush()

    def __getitem__(self, idx: int):
        """
        Retrieve samples from preloaded RAM arrays and the label from self.target[idx].
        """
        sample = {
            "types": torch.from_numpy(self._ram_types[idx].copy()).long(),
            "indices": torch.from_numpy(self._ram_indices[idx].copy()).long(),
            "hops": torch.from_numpy(self._ram_hops[idx].copy()).long(),
            "times": torch.from_numpy(self._ram_times[idx].copy()),
        }
        if self.is_bounded:
            sample["groups"] = torch.from_numpy(self._ram_groups[idx].copy()).long()
        if self.is_profile:
            sample["profile_tx_indices"] = torch.from_numpy(self._ram_profile_tx[idx].copy()).long()
            # seed time, for the relative times of the history rows in collate
            if self.time is not None:
                sample["seed_time"] = self.time[idx].item()
            else:
                sample["seed_time"] = 0.0
        start = self._ram_offsets[idx]
        end_ = self._ram_offsets[idx + 1]
        if start == end_:
            eidx = torch.zeros((2, 0), dtype=torch.long)
        else:
            eidx = torch.from_numpy(self._ram_edges[:, start:end_].copy()).long()
        sample["edge_index"] = eidx

        # retrieve label from self.target
        label = self.target[idx] if self.target is not None else None

        # needed for global module
        sample["first_type"] = sample["types"][0].item()
        sample["first_index"] = sample["indices"][0].item()

        # store the "global index" for ordering
        sample["global_idx"] = idx
        return sample, label

    def collate(self, batch: List[Tuple[dict, Optional[torch.Tensor]]]):
        samples, labels = zip(*batch)  
        
        neighbor_types = torch.stack([s["types"] for s in samples], dim=0)  # [B, K]
        neighbor_indices = torch.stack([s["indices"] for s in samples], dim=0)
        neighbor_hops = torch.stack([s["hops"] for s in samples], dim=0)
        neighbor_times = torch.stack([s["times"] for s in samples], dim=0)

        out = {
            "neighbor_types": neighbor_types,
            "neighbor_indices": neighbor_indices,
            "neighbor_hops": neighbor_hops,
            "neighbor_times": neighbor_times
        }

        # group ids (only with the counterparty bound)
        if self.is_bounded:
            out["neighbor_groups"] = torch.stack([s["groups"] for s in samples], dim=0)

        # history rows of the profile branch (only for profile constructions)
        if self.is_profile:
            out["profile_tx_indices"] = torch.stack([s["profile_tx_indices"] for s in samples], dim=0)

        # labels if available
        if self.target is not None:
            out["labels"] = torch.stack(labels, dim=0)
        else:
            out["labels"] = None

        # global node indices for the seed node (the first token)
        # needed for global module
        first_types = [s["first_type"] for s in samples]
        first_indices = [s["first_index"] for s in samples]
        out["node_indices"] = torch.tensor(
            self.get_global_index(first_types, first_indices),
            dtype=torch.long
        )

        B, K = neighbor_types.shape
        grouped_tfs = {}
        grouped_positions = {}
        for t_id in range(len(self.node_types)):
            # For each possible type, find which neighbors are that type
            mask = (neighbor_types == t_id)
            if not mask.any():
                continue
            
            type_str = self.index_to_node_type[t_id]
            
            
            local_idxs = neighbor_indices[mask]  # 1D, length = #neighbors-of-this-type

            # an offset for each [b, k]
            # 'torch.nonzero(mask, as_tuple=False)' gives shape [N, 2] with (b, k)
            offsets_list = []
            positions_2d = torch.nonzero(mask, as_tuple=False)
            for (b, k) in positions_2d.tolist():
                offset = b * K + k   # Flatten (b, k) into one integer
                offsets_list.append(offset)

            grouped_tfs[t_id] = self.data[type_str].tf[local_idxs]
            grouped_positions[t_id] = offsets_list

        flat_batch_idx = torch.arange(B).unsqueeze(1).expand(B, K).reshape(-1).tolist()
        flat_nbr_idx = torch.arange(K).repeat(B).tolist()
        
        global_idxs = [s["global_idx"] for s in samples]
        global_idxs = torch.tensor(global_idxs, dtype=torch.long)

        out.update({
            "grouped_tfs": grouped_tfs,
            "grouped_indices": grouped_positions,
            "flat_batch_idx": flat_batch_idx,
            "flat_nbr_idx": flat_nbr_idx,
            "global_idx": global_idxs,
        })
        
        # handling for subgraph adjs for each sample in a batch
        batched_edges = []
        batch_vec = []
        node_offset = 0

        for i, sample in enumerate(samples):
            eidx = sample["edge_index"]  # shape [2, E_i]
            K_i = sample["types"].size(0)  # # of nodes in this subgraph

            # shift
            shifted = eidx + node_offset
            batched_edges.append(shifted)

            # fill 'batch' vector
            sub_batch = torch.full((K_i,), i, dtype=torch.long)
            batch_vec.append(sub_batch)

            node_offset += K_i

        edge_index = torch.cat(batched_edges, dim=1) if batched_edges else torch.zeros((2,0), dtype=torch.long)
        batch_out = torch.cat(batch_vec, dim=0) if batch_vec else torch.zeros((0,), dtype=torch.long)

        out.update({
            "edge_index": edge_index,  # shape [2, total_E]
            "batch": batch_out         # shape [total_nodes]
        })

        # Profile branch: features and relative times of the history rows
        if self.is_profile:
            profile_tx_indices = out["profile_tx_indices"]  # [B, 2*M]
            B, two_M = profile_tx_indices.shape
            
            # Get TensorFrame features for profile transactions
            # Valid indices are >= 0, padding is -1
            valid_mask = (profile_tx_indices >= 0)  # [B, 2*M]
            
            # Flatten and filter valid indices
            flat_indices = profile_tx_indices.view(-1)  # [B * 2*M]
            
            # Get valid transaction indices (replace -1 with 0 for indexing, will be masked later)
            safe_indices = flat_indices.clamp(min=0)
            
            # The history rows live in the seed table, or in the task's history table on
            # entity-level tasks.
            tx_type_str = PROFILE_HISTORY_NODE_TYPE or "transaction"
            if tx_type_str in self.data.node_types:
                profile_tf = self.data[tx_type_str].tf[safe_indices]  # TensorFrame for all positions
                out["profile_tf"] = profile_tf
                out["profile_valid_mask"] = valid_mask  # [B, 2*M]
                
                # Compute relative time: (seed_time - tx_time) / (60*60*24)
                seed_times = torch.tensor([s["seed_time"] for s in samples], dtype=torch.float32)  # [B]
                if hasattr(self.data[tx_type_str], "time"):
                    tx_times = self.data[tx_type_str].time[safe_indices].view(B, two_M)  # [B, 2*M]
                    # relative_time_days = (seed_time - tx_time) / 86400
                    profile_rel_times = (seed_times.unsqueeze(1) - tx_times) / (60 * 60 * 24)  # [B, 2*M]
                    # Zero out padding positions
                    profile_rel_times = profile_rel_times * valid_mask.float()
                else:
                    profile_rel_times = torch.zeros(B, two_M)
                out["profile_rel_times"] = profile_rel_times  # [B, 2*M]

        return out
