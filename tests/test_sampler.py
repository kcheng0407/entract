"""Unit test of the side-balanced and counterparty-bounded samplers on a small synthetic graph.

Run from the repository root, in the environment of requirements.txt:

    python tests/test_sampler.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "relgt"))

import utils  # noqa: E402


# --- a minimal stand-in for the HeteroData object: only node times are read ------------------
class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def __le__(self, other):
        return self.value <= other


class _Timed:
    def __init__(self, times):
        self.time = [_Scalar(t) for t in times]


class _Static:
    pass


class _Data:
    def __init__(self, tx_times):
        self._stores = {"transaction": _Timed(tx_times), "profile": _Static(), "merchant": _Static()}

    def __getitem__(self, node_type):
        return self._stores[node_type]


DAY = 86400.0
SEED_TX = 0
SEED_TIME = 100 * DAY
A, B = ("profile", 0), ("profile", 1)                       # the two parents of the seed
C1, C2, C3, D1 = ("profile", 2), ("profile", 3), ("profile", 4), ("profile", 5)
SHOP = ("merchant", 0)

# transaction id -> (first parent, second parent, time in days)
TRANSACTIONS = {
    0: (A, B, 100),      # the seed
    1: (A, C1, 90),      # A has three earlier events with C1 ...
    2: (C1, A, 95),
    3: (A, C1, 80),
    4: (A, C2, 97),      # ... one with C2 ...
    5: (A, C3, 101),     # ... and one with C3 after the seed, which must never be sampled
    6: (D1, B, 99),      # B has two earlier events with D1 ...
    7: (B, D1, 70),
    8: (B, SHOP, 60),    # ... and one with a merchant
}
N_PROFILE, N_MERCHANT = 30, 3                               # the unused rows serve as padding


def build_graph():
    adjacency = {
        "transaction": [set() for _ in TRANSACTIONS],
        "profile": [set() for _ in range(N_PROFILE)],
        "merchant": [set() for _ in range(N_MERCHANT)],
    }
    side_index = {}
    for tx, (first, second, _day) in TRANSACTIONS.items():
        for node in (first, second):
            adjacency["transaction"][tx].add(node)
            adjacency[node[0]][node[1]].add(("transaction", tx))
        side_index[tx] = {"sender": {first}, "receiver": {second}}
    data = _Data([TRANSACTIONS[tx][2] * DAY for tx in sorted(TRANSACTIONS)])
    return adjacency, side_index, data


def install_globals(adjacency, side_index, data):
    static_nodes = [("profile", i) for i in range(N_PROFILE)] + [("merchant", i) for i in range(N_MERCHANT)]
    all_nodes = [("transaction", i) for i in TRANSACTIONS] + static_nodes
    utils.init_worker_globals(adjacency, all_nodes, side_index, static_nodes, data=data)


def test_sided_recency():
    adjacency, side_index, data = build_graph()
    import random
    candidates = utils.gather_sided_with_seed_time(
        adjacency, side_index, data, SEED_TX, SEED_TIME, 2, random.Random(0))
    nodes = {(c[0], c[1]) for c in candidates}
    assert ("transaction", 5) not in nodes, "an event after the seed was gathered"
    assert ("transaction", SEED_TX) not in nodes

    # budget 6: three slots per side, each filled with that side's most recent rows
    chosen = utils._sample_sided_recent(candidates, 6, random.Random(0))
    by_side = {"sender": [], "receiver": []}
    for node_type, idx, hop, rel_days, side in chosen:
        by_side[side].append((node_type, idx))
    assert len(chosen) == 6 and len(by_side["sender"]) == 3 and len(by_side["receiver"]) == 3
    # the parent has relative time 0, so it ranks first; then the most recent events
    assert by_side["sender"] == [A, ("transaction", 4), ("transaction", 2)]
    assert by_side["receiver"] == [B, ("transaction", 6), ("transaction", 7)]

    # a short side passes its unused slots to the other side: with budget 9 the second parent
    # has only 4 candidates for its 4 slots, and the first parent takes the remaining 5
    chosen = utils._sample_sided_recent(candidates, 9, random.Random(0))
    assert len(chosen) == 9 and len({(c[0], c[1]) for c in chosen}) == 9
    assert sum(c[4] == "receiver" for c in chosen) == 4


def test_counterparty_bound():
    adjacency, side_index, data = build_graph()
    senders, receivers, info = utils.gather_counterparties(
        adjacency, side_index, data, SEED_TX, SEED_TIME)
    assert senders == [A] and receivers == [B]
    grouped = {cp: (sorted(e[1] for e in events), side) for cp, events, side in info}
    assert grouped == {
        C1: ([1, 2, 3], "sender"), C2: ([4], "sender"),
        D1: ([6, 7], "receiver"), SHOP: ([8], "receiver"),
    }, grouped                                               # C3's event is after the seed

    tokens, groups = utils._sample_bounded(senders, receivers, info, 20, data, SEED_TIME)
    ids = [(t[0], t[1]) for t in tokens]
    hops = [t[2] for t in tokens]
    # the two parents, then one (counterparty, most recent event) pair per counterparty; the
    # sides alternate and each side is ordered by the time of the pair's event
    assert ids == [
        A, B,
        C2, ("transaction", 4),        # first parent, day 97
        D1, ("transaction", 6),        # second parent, day 99
        C1, ("transaction", 2),        # first parent, day 95: the latest of C1's three events
        SHOP, ("transaction", 8),      # second parent, day 60
    ], ids
    assert hops == [1, 1, 3, 2, 3, 2, 3, 2, 3, 2]
    assert groups == [1, 2, 3, 3, 4, 4, 5, 5, 6, 6], groups   # a pair shares one group
    assert len(set(ids)) == len(ids)

    # the budget is respected and never splits the ranking order
    tokens, groups = utils._sample_bounded(senders, receivers, info, 5, data, SEED_TIME)
    assert [(t[0], t[1]) for t in tokens] == [A, B, C2, ("transaction", 4), D1]
    assert groups == [1, 2, 3, 3, 4]


def test_token_sets():
    adjacency, side_index, data = build_graph()
    install_globals(adjacency, side_index, data)
    K = 16
    for strategy in ("recent+sided_2hop", "edge_agg_full_sided_2hop"):
        seed_val = utils._stable_seed("transaction", SEED_TX, SEED_TIME, K, strategy, 0)
        args = (K, "transaction", SEED_TX, SEED_TIME, seed_val, strategy)
        node_type, idx, tokens, edge_index, groups = utils._process_one_seed(args)
        assert (node_type, idx) == ("transaction", SEED_TX)
        assert len(tokens) == K and len(groups) == K
        assert tokens[0][:3] == ("transaction", SEED_TX, 0) and groups[0] == 0
        ids = [(t[0], t[1]) for t in tokens]
        assert len(set(ids)) == K, "duplicate token"
        assert ("transaction", 5) not in ids, "an event after the seed was sampled"
        assert all(t[3] >= 0 for t in tokens), "negative relative time"
        # every edge joins two tokens that are adjacent in the graph
        for src, dst in edge_index.T.tolist():
            assert ids[dst] in adjacency[ids[src][0]][ids[src][1]]
        # the same seed gives the same tokens
        assert utils._process_one_seed(args)[2] == tokens
        if strategy == "edge_agg_full_sided_2hop":
            # two parents and four pairs are real tokens; the remaining slots are padding rows
            # that share the last group
            pad_group = max(groups)
            assert sum(g == pad_group for g in groups) == K - 1 - 10
            assert sorted(set(groups)) == list(range(pad_group + 1))
        else:
            assert groups == [0] * K

    # the profile branch reads the M most recent earlier events of each parent
    strategy = "recent+sided_2hop_profile"
    utils.GLOBAL_ACCOUNT_FLOW = {
        "outgoing": {A: {0, 1, 3, 4, 5}, B: {7, 8}, C1: {2}, D1: {6}},
        "incoming": {B: {0, 6}, A: {2}, C1: {1, 3}, C2: {4}, C3: {5}, D1: {7}, SHOP: {8}},
    }
    seed_val = utils._stable_seed("transaction", SEED_TX, SEED_TIME, K, "recent+sided_2hop", 0)
    result = utils._process_one_seed_with_profile((K, "transaction", SEED_TX, SEED_TIME, seed_val, strategy))
    history = result[5]
    M = utils.PROFILE_M
    assert len(history) == 2 * M
    assert history[:4] == [4, 2, 1, 3] and set(history[4:M]) == {-1}      # A: days 97, 95, 90, 80
    assert history[M:M + 3] == [6, 7, 8] and set(history[M + 3:]) == {-1}  # B: days 99, 70, 60


if __name__ == "__main__":
    test_sided_recency()
    test_counterparty_bound()
    test_token_sets()
    print("ALL SAMPLER TESTS PASSED")
