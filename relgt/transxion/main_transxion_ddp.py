from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import BCEWithLogitsLoss, L1Loss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from relbench.base import TaskType
from torch_frame import stype
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_geometric.seed import seed_everything
from tqdm import tqdm
import time as _time
import psutil

THIS_DIR = Path(__file__).resolve().parent
RELGT_DIR = THIS_DIR.parent
sys.path.insert(0, str(RELGT_DIR))

from model import RelGT
from transxion_relbench import (
    TransXionDataset,
    TransXionFraudTask,
    ensure_timestamp_ns,
)
import utils as _utils
from utils import GloveTextEmbedding, RelGTTokens

from relbench.modeling.graph import make_pkey_fkey_graph
from relbench.modeling.utils import get_stype_proposal


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../TransXion/data")
    parser.add_argument("--dataset", type=str, default="transxion",
                        choices=["transxion", "relbench"],
                        help="transxion: the rel-transxion task built from the TransXion files in --data_dir. "
                             "relbench: a RelBench task through relbench_shim.")
    parser.add_argument("--relbench_dataset", type=str, default="rel-avito",
                        help="Only used when --dataset relbench")
    parser.add_argument("--relbench_task", type=str, default="searchstream-click",
                        help="Only used when --dataset relbench")
    parser.add_argument("--tune_metric", type=str, default="",
                        help="Checkpoint-selection and early-stopping metric on validation. Empty keeps the "
                             "task default (average_precision for classification, mae for regression).")
    parser.add_argument("--cache_dir", type=str, default="transxion/cache")
    parser.add_argument("--out_dir", type=str, default="transxion/results")
    parser.add_argument("--run_name", type=str, default="transxion-relgt")
    parser.add_argument("--precompute", action="store_true", default=True)
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip training: load <out_dir>/<run_name>/best.pt and write predictions. Outputs get "
                             "the suffix in RELGT_EVAL_SUFFIX (default _eval_only) so metrics.json is never overwritten. "
                             "RELGT_EVAL_SKIP_VAL=1 scores the test split only.")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--gt_conv_type", type=str, default="full")
    parser.add_argument("--ablate", type=str, default="none")
    parser.add_argument("--gnn_pe_dim", type=int, default=0)
    parser.add_argument("--num_neighbors", type=int, default=128)
    parser.add_argument(
        "--sample_strategy",
        type=str,
        choices=sorted(_utils.SUPPORTED_SAMPLE_STRATEGIES),
        default="random_2hop",
        help="Context construction; see SUPPORTED_SAMPLE_STRATEGIES in relgt/utils.py.",
    )
    parser.add_argument(
        "--agg_level",
        type=str,
        choices=["none", "two"],
        default="none",
        help="'two' pools each counterparty and its event into one token (the counterparty "
        "bound; requires --sample_strategy edge_agg_full_sided_2hop). 'none' disables pooling.",
    )
    parser.add_argument(
        "--use_profile", type=int, default=0,
        help="If 1, enable the profile branch: cross-attention from the seed to the history "
        "rows of its parents. Requires a construction that stores them.",
    )
    parser.add_argument("--sampling_seed", type=int, default=0)
    parser.add_argument("--num_centroids", type=int, default=2048)
    parser.add_argument("--ff_dropout", type=float, default=0.1)
    parser.add_argument("--attn_dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.00001)
    parser.add_argument("--max_steps_per_epoch", type=int, default=1000)
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping: stop if the validation metric has not improved for this many "
        "epochs (0 = disabled, run all epochs).",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--train_num_workers", type=int, default=-1,
                        help="DataLoader workers during training. -1 means use --num_workers. "
                             "Keep this low: the RAM-loaded cache is copy-on-write across workers, "
                             "so each worker that touches it multiplies memory. Precompute still "
                             "uses --num_workers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_text_embedder", action="store_true")
    parser.add_argument("--max_transactions", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.agg_level != "none" and args.sample_strategy not in _utils.BOUNDED_SAMPLE_STRATEGIES:
        raise ValueError(
            f"--agg_level={args.agg_level!r} requires --sample_strategy in "
            f"{sorted(_utils.BOUNDED_SAMPLE_STRATEGIES)} (got {args.sample_strategy!r}); "
            f"the model needs the per-token group ids."
        )
    if args.use_profile and args.sample_strategy not in _utils.PROFILE_SAMPLE_STRATEGIES:
        raise ValueError(
            f"--use_profile=1 requires --sample_strategy in {sorted(_utils.PROFILE_SAMPLE_STRATEGIES)} "
            f"(got {args.sample_strategy!r}); the precompute must store the history rows."
        )
    # DataLoader workers for training are set separately from the precompute workers: the token
    # cache is held in RAM and every worker that touches it copies memory pages.
    _tw = args.num_workers if args.train_num_workers < 0 else args.train_num_workers
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    seed_everything(args.seed)
    torch.set_num_threads(1)

    if local_rank == 0:
        print(f"Run: {args.run_name}")
        print(f"Data dir: {args.data_dir}")
        print(f"Cache dir: {args.cache_dir}")
        print(f"Out dir: {args.out_dir}")
        print(f"Sample strategy: {args.sample_strategy}")
        print(f"Sampling seed: {args.sampling_seed}")

    if args.dataset == "relbench":
        # A RelBench task, presented by relbench_shim as a seed table with its two parent
        # tables, so that the same sampler serves every task. Splits and labels are the
        # official ones.
        from relbench_shim import RelBenchShimDataset, RelBenchShimTask

        dataset = RelBenchShimDataset(
            dataset_name=args.relbench_dataset,
            task_name=args.relbench_task,
            cache_dir=f"{args.cache_dir}/relbench_db",
            max_transactions=args.max_transactions,
        )
        task = RelBenchShimTask(dataset)
        # Entity-level tasks name a separate history table for the profile branch.
        hist_spec = dataset.spec.get("profile_history")
        _utils.PROFILE_HISTORY_NODE_TYPE = "profile_history" if hist_spec is not None else None
    else:
        dataset = TransXionDataset(
            data_dir=args.data_dir,
            cache_dir=f"{args.cache_dir}/relbench_db",
            max_transactions=args.max_transactions,
        )
        task = TransXionFraudTask(dataset)
    # Regression: width-1 head, no sigmoid, L1 loss, and a lower-is-better validation metric.
    is_regression = getattr(task, "task_type", None) == TaskType.REGRESSION
    tune_metric = "mae" if is_regression else "average_precision"
    if args.tune_metric:
        # The comparison direction below follows is_regression, so a classification override
        # must be a higher-is-better metric.
        assert not is_regression or args.tune_metric in ("mae", "rmse"), args.tune_metric
        tune_metric = args.tune_metric
        if local_rank == 0:
            print(f"tune_metric overridden: val {tune_metric}")
    if local_rank == 0 and is_regression:
        print(f"Task type: regression, tune on val {tune_metric} (lower is better)")
    db = dataset.get_db()
    tx_table = db.table_dict["transaction"]
    tx_table.df["timestamp"] = ensure_timestamp_ns(tx_table.df["timestamp"])

    stypes_cache_path = Path(f"{args.cache_dir}/stypes.json")
    if stypes_cache_path.exists():
        with open(stypes_cache_path, "r") as f:
            col_to_stype_dict = json.load(f)
        for table, col_to_stype in col_to_stype_dict.items():
            for col, stype_str in col_to_stype.items():
                col_to_stype[col] = stype(stype_str)
    else:
        col_to_stype_dict = get_stype_proposal(db)
        if args.no_text_embedder:
            for col_to_stype in col_to_stype_dict.values():
                for col, col_stype in list(col_to_stype.items()):
                    if col_stype in {stype.text_embedded, stype.text_tokenized}:
                        col_to_stype[col] = stype.categorical
        stypes_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stypes_cache_path, "w") as f:
            json.dump(col_to_stype_dict, f, indent=2, default=str)

    if args.no_text_embedder:
        for col_to_stype in col_to_stype_dict.values():
            for col, col_stype in list(col_to_stype.items()):
                if col_stype in {stype.text_embedded, stype.text_tokenized}:
                    col_to_stype[col] = stype.categorical

    text_embedder_cfg = None
    if not args.no_text_embedder:
        text_embedder_cfg = TextEmbedderConfig(
            text_embedder=GloveTextEmbedding(device=f"cuda:{local_rank}"),
            batch_size=256,
        )

    data, col_stats_dict = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=col_to_stype_dict,
        text_embedder_cfg=text_embedder_cfg,
        cache_dir=f"{args.cache_dir}/materialized",
    )
    if args.dataset == "relbench":
        # Sub-second rows after a whole-second seed must not round down onto it (label leak
        # on rel-event); see ceil_graph_times_to_seconds. TransXion is left untouched.
        _changed = _utils.ceil_graph_times_to_seconds(data, db)
        if local_rank == 0:
            print(f"[time] node times rounded up to the second, rows changed per table: {_changed}")

    # Use deferred loading: precompute all splits first, then load all into RAM
    os.environ["RELGT_DEFER_LOAD"] = "1"
    token_data = {
        split: RelGTTokens(
            data=data,
            task=task,
            K=args.num_neighbors,
            split=split,
            undirected=True,
            precompute=args.precompute,
            precomputed_dir=f"{args.cache_dir}/tokens",
            num_workers=args.num_workers,
            train_stage="finetune",
            sample_strategy=args.sample_strategy,
            sampling_seed=args.sampling_seed,
        )
        for split in ((["test"] if os.environ.get("RELGT_EVAL_SKIP_VAL") else ["val", "test"])
                      if args.eval_only else ["train", "val", "test"])
    }
    # Now load all into RAM after all precomputes are done
    del os.environ["RELGT_DEFER_LOAD"]
    for split in token_data:
        token_data[split].ensure_loaded()
    from utils import release_sampling_globals
    release_sampling_globals()  # precompute is over; drop the adjacency before loaders fork
    if os.environ.get("RELGT_PRECOMPUTE_ONLY") == "1":
        # Token caches are written; a separate training run reuses them.
        if local_rank == 0:
            print("[precompute-only] caches ready for", list(token_data), "-> exit", flush=True)
        if dist.is_available() and dist.is_initialized():
            dist.barrier(); dist.destroy_process_group()
        return

    # shape parameters are identical across splits; eval_only has no train split
    ref = token_data["train"] if not args.eval_only else token_data.get("val", token_data["test"])

    loader_dict: Dict[str, DataLoader] = {}
    if not args.eval_only:
        train_sampler = DistributedSampler(token_data["train"], shuffle=True, seed=args.seed)
        loader_train = DataLoader(
            token_data["train"],
            batch_size=args.batch_size,
            sampler=train_sampler,
            collate_fn=token_data["train"].collate,
            num_workers=_tw,
            persistent_workers=_tw > 0,
            pin_memory=True,
        )
        loader_dict["train"] = loader_train
    _ew = 0 if args.eval_only else _tw  # eval_only runs without workers
    for split in [s_ for s_ in ["val", "test"] if s_ in token_data]:
        sampler = DistributedSampler(token_data[split], shuffle=False, seed=args.seed)
        loader_dict[split] = DataLoader(
            token_data[split],
            batch_size=args.batch_size,
            sampler=sampler,
            collate_fn=token_data[split].collate,
            num_workers=_ew,
            persistent_workers=_ew > 0,
            pin_memory=True,
        )

    model = RelGT(
        num_nodes=ref.data.num_nodes,
        max_neighbor_hop=ref.max_neighbor_hop,
        node_type_map=ref.node_type_to_index,
        col_names_dict={
            node_type: ref.data[node_type].tf.col_names_dict
            for node_type in ref.data.node_types
        },
        col_stats_dict=col_stats_dict,
        local_num_layers=args.num_layers,
        channels=args.channels,
        out_channels=1,
        global_dim=args.channels // 2,
        heads=args.num_heads,
        ff_dropout=args.ff_dropout,
        attn_dropout=args.attn_dropout,
        conv_type=args.gt_conv_type,
        ablate=args.ablate,
        gnn_pe_dim=args.gnn_pe_dim,
        num_centroids=args.num_centroids,
        sample_node_len=args.num_neighbors,
        agg_level=args.agg_level,
        use_profile=bool(args.use_profile),
        profile_source_node_type=_utils.PROFILE_HISTORY_NODE_TYPE or "transaction",
        args=args,
    ).to(device)

    for _, param in model.named_parameters():
        if param.dtype == torch.int16:
            param.data = param.data.to(torch.int64)
    for _, buf in model.named_buffers():
        if buf.dtype == torch.int16:
            buf.data = buf.data.to(torch.int64)

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    if args.eval_only:
        pw = None if is_regression else 1.0
        loss_fn = L1Loss() if is_regression else BCEWithLogitsLoss()
    elif is_regression:
        pw = None
        if local_rank == 0:
            tgt = token_data["train"].target
            t = tgt.numpy() if hasattr(tgt, "numpy") else np.asarray(tgt)
            print(f"Regression target: n={len(t)} mean={t.mean():.4f} "
                  f"std={t.std():.4f} min={t.min():.4f} max={t.max():.4f}")
        loss_fn = L1Loss()
    else:
        num_pos = token_data["train"].target.sum().item()
        num_neg = len(token_data["train"]) - num_pos
        pw = min(num_neg / max(num_pos, 1), 10.0)
        if local_rank == 0:
            print(f"Class balance: {num_pos} pos / {num_neg} neg, pos_weight={pw:.1f}")
        loss_fn = BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr * dist.get_world_size(),
        weight_decay=args.weight_decay,
    )
    output_path = Path(args.out_dir) / args.run_name
    if local_rank == 0:
        output_path.mkdir(parents=True, exist_ok=True)
        # Dataset info
        print()
        print("=== Dataset ===")
        for split in token_data:
            n = len(token_data[split])
            tgt = token_data[split].target
            if tgt is not None:
                pos = tgt.sum().item()
                rate = pos / n * 100
                if is_regression:
                    print(f"  {split:5s}: {n:>10,} samples")
                else:
                    print(f"  {split:5s}: {n:>10,} samples | {int(pos):>5,} positive | rate={rate:.4f}%")
            else:
                print(f"  {split:5s}: {n:>10,} samples | target masked")
        print()
        # Hyperparameters
        print(f"=== Hyperparameters ===")
        hparams = {
            "K": args.num_neighbors,
            "sample_strategy": args.sample_strategy,
            "agg_level": args.agg_level,
            "use_profile": args.use_profile,
            "sampling_seed": args.sampling_seed,
            "layers": args.num_layers,
            "channels": args.channels,
            "heads": args.num_heads,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "epochs": args.epochs,
            "patience": args.patience,
            "max_steps_per_epoch": args.max_steps_per_epoch,
            "gt_conv_type": args.gt_conv_type,
            "pos_weight": round(pw, 1) if pw is not None else None,
            "ff_dropout": args.ff_dropout,
            "attn_dropout": args.attn_dropout,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "no_text_embedder": args.no_text_embedder,
            "num_workers": args.num_workers,
        }
        print("{\n" + "\n".join(f"  '{k}': {v!r}," for k, v in hparams.items()) + "\n}")
        print()

    def move_batch(batch):
        grouped_tf_dict = {
            "grouped_tfs": batch["grouped_tfs"],
            "grouped_indices": batch["grouped_indices"],
            "flat_batch_idx": batch["flat_batch_idx"],
            "flat_nbr_idx": batch["flat_nbr_idx"],
        }
        # group ids, only present with the counterparty bound
        groups = batch["neighbor_groups"].to(device) if "neighbor_groups" in batch else None
        # history rows of the profile branch, only present for profile constructions
        profile_data = {}
        if "profile_tx_indices" in batch:
            profile_data["profile_tx_indices"] = batch["profile_tx_indices"].to(device)
            profile_data["profile_valid_mask"] = batch["profile_valid_mask"].to(device)
            profile_data["profile_tf"] = batch.get("profile_tf")  # TensorFrame, keep on CPU for now
            profile_data["profile_rel_times"] = batch.get("profile_rel_times")
            if profile_data["profile_rel_times"] is not None:
                profile_data["profile_rel_times"] = profile_data["profile_rel_times"].to(device)
        return (
            batch["neighbor_types"].to(device),
            batch["node_indices"].to(device),
            batch["neighbor_hops"].to(device),
            batch["neighbor_times"].to(device),
            grouped_tf_dict,
            batch["edge_index"].to(device),
            batch["batch"].to(device),
            groups,
            profile_data,
        )

    def train_epoch(epoch: int) -> float:
        model.train()
        train_sampler.set_epoch(epoch)
        loss_accum = count_accum = 0
        total_steps = min(len(loader_dict["train"]), args.max_steps_per_epoch)
        t0 = _time.time()
        for step, batch in enumerate(loader_dict["train"], 1):
            nt, ni, nh, ntime, gtf, edge_index, batch_vec, groups, profile_data = move_batch(batch)
            labels = batch["labels"].to(device).float()
            if epoch == 1 and step == 1 and local_rank == 0:
                B, K = nt.shape
                print(f"=== Shape Trace (first batch) ===")
                print(f"  neighbor_types:   [{B}, {K}]")
                print(f"  neighbor_indices: [{B}, {K}]")
                print(f"  neighbor_hops:    [{B}, {K}]")
                print(f"  neighbor_times:   [{B}, {K}]")
                print(f"  edge_index:       {list(edge_index.shape)}")
                print(f"  batch_vec:        [{batch_vec.shape[0]}]  (B*K={B*K})")
                for tid, tf in gtf["grouped_tfs"].items():
                    if tf is not None and hasattr(tf, 'feat_dict'):
                        sizes = {k: v.shape for k, v in tf.feat_dict.items()}
                        print(f"  grouped_tfs[{tid}]: {sizes}")
                    elif tf is not None:
                        print(f"  grouped_tfs[{tid}]: {type(tf).__name__}")
                    else:
                        print(f"  grouped_tfs[{tid}]: None")
                if profile_data:
                    print(f"  profile_tx_indices: {list(profile_data['profile_tx_indices'].shape)}")
                print(f"=================================")
                print()
            optimizer.zero_grad()
            pred = model(nt, ni, nh, ntime, gtf, edge_index=edge_index, batch=batch_vec,
                         neighbor_groups=groups, profile_data=profile_data).view(-1)
            loss = loss_fn(pred, labels)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_accum += loss.detach().item() * pred.size(0)
            count_accum += pred.size(0)
            if step >= args.max_steps_per_epoch:
                break
        elapsed = _time.time() - t0
        speed = step / elapsed if elapsed > 0 else 0
        if local_rank == 0:
            mins, secs = divmod(int(elapsed), 60)
            print(f"  train: {step} steps | {speed:.1f} it/s | {mins}m{secs:02d}s")
        return loss_accum / max(count_accum, 1)

    @torch.no_grad()
    def predict(split: str, epoch: int):
        loader = loader_dict[split]
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        model.module.eval()
        pred_list, idx_list = [], []
        t0 = _time.time()
        n_steps = 0
        for batch in loader:
            nt, ni, nh, ntime, gtf, edge_index, batch_vec, groups, profile_data = move_batch(batch)
            pred = model.module(nt, ni, nh, ntime, gtf, edge_index=edge_index, batch=batch_vec,
                                neighbor_groups=groups, profile_data=profile_data)
            pred = pred.view(-1) if is_regression else torch.sigmoid(pred.view(-1))  # raw value, no sigmoid, for regression
            pred_list.append(pred.cpu().numpy())
            idx_list.append(batch["global_idx"].cpu().numpy())
            n_steps += 1
        elapsed = _time.time() - t0
        speed = n_steps / elapsed if elapsed > 0 else 0
        if local_rank == 0:
            mins, secs = divmod(int(elapsed), 60)
            print(f"  {split}: {n_steps} steps | {speed:.1f} it/s | {mins}m{secs:02d}s")

        local_preds = np.concatenate(pred_list) if pred_list else np.array([])
        local_idxs = np.concatenate(idx_list) if idx_list else np.array([])
        gathered = [None for _ in range(dist.get_world_size())] if local_rank == 0 else None
        dist.gather_object((local_idxs, local_preds), object_gather_list=gathered, dst=0)
        if local_rank != 0:
            return None
        all_preds = np.full((len(loader.dataset),), -100.0)
        for g_idx, g_pred in gathered:
            for idx, pred in zip(g_idx, g_pred):
                all_preds[idx] = pred
        return all_preds

    best_metric = math.inf if is_regression else -math.inf
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    if local_rank == 0:
        print(f"Config: K={args.num_neighbors} | layers={args.num_layers} | "
              f"ch={args.channels} | heads={args.num_heads} | batch={args.batch_size}")
        print()

    if args.eval_only:
        ckpt = output_path / "best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"--eval_only needs {ckpt}")
        best_state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if local_rank == 0:
            print(f"[eval_only] loaded {ckpt}, skipping training")
        epoch_range = range(0)
    else:
        epoch_range = range(1, args.epochs + 1)

    for epoch in epoch_range:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        train_loss = train_epoch(epoch)
        dist.barrier()
        val_pred = predict("val", epoch)
        if local_rank == 0:
            val_metrics = task.evaluate(val_pred, task.get_table("val"))
            # Memory stats
            ram_gb = psutil.Process().memory_info().rss / 1e9
            if torch.cuda.is_available():
                gpu_peak_mb = torch.cuda.max_memory_allocated(device) / 1e6
                mem_str = f"  memory: RAM {ram_gb:.1f}GB | GPU peak {gpu_peak_mb:.0f}MiB"
            else:
                mem_str = f"  memory: RAM {ram_gb:.1f}GB | GPU: N/A"
            print(f"Epoch {epoch:02d} train_loss={train_loss:.6f} val={val_metrics}")
            print(mem_str)
            improved = (
                val_metrics[tune_metric] <= best_metric if is_regression
                else val_metrics[tune_metric] >= best_metric
            )
            if improved:
                best_metric = val_metrics[tune_metric]
                best_state = copy.deepcopy(model.module.state_dict())
                torch.save(best_state, output_path / "best.pt")
                best_epoch = epoch
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        # Early stopping (monitor val tune_metric, the same metric best.pt is selected on).
        # Rank 0 decides; broadcast so all ranks break together (DDP-correct).
        stop_flag = torch.zeros(1, device=device)
        if local_rank == 0 and args.patience > 0 and epochs_no_improve >= args.patience:
            print(
                f"Early stop at epoch {epoch}: val {tune_metric} no improvement for "
                f"{args.patience} epochs (best={best_metric:.4f} at epoch {best_epoch})"
            )
            stop_flag[0] = 1.0
        dist.broadcast(stop_flag, src=0)
        dist.barrier()
        if stop_flag.item() > 0.5:
            break

    if local_rank == 0 and best_state is not None:
        model.module.load_state_dict(best_state)
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    for buf in model.buffers():
        dist.broadcast(buf.data, src=0)
    dist.barrier()

    val_pred = predict("val", 0) if "val" in loader_dict else None
    test_pred = predict("test", 0)
    if local_rank == 0:
        test_eval = test_pred
        if is_regression:
            # RelBench convention: test predictions of a regression task are clipped to the
            # 2nd-98th percentile of the training labels. test_pred.npy keeps the raw values.
            train_labels = task.get_table("train").df[task.target_col].to_numpy(dtype=float)
            lo, hi = np.percentile(train_labels, [2, 98])
            test_eval = np.clip(test_pred, lo, hi)
        metrics = {
            "val_metrics": task.evaluate(val_pred, task.get_table("val")) if val_pred is not None else None,
            "test_metrics": task.evaluate(test_eval, task.get_table("test", mask_input_cols=False)),
            "args": vars(args),
        }
        # eval_only writes to suffixed files so a finished run's metrics.json is never overwritten
        suffix = os.environ.get("RELGT_EVAL_SUFFIX", "_eval_only") if args.eval_only else ""
        with open(output_path / f"metrics{suffix}.json", "w") as f:
            json.dump(metrics, f, indent=2)
        if val_pred is not None:
            np.save(output_path / f"val_pred{suffix}.npy", val_pred)
        np.save(output_path / f"test_pred{suffix}.npy", test_pred)
        print(f"Saved outputs to {output_path}")
        print(metrics)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
