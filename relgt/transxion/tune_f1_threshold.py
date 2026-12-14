#!/usr/bin/env python3
"""Validation-tuned F1 for TransXion runs, computed from the predictions each run saves.

metrics.json reports F1 at the fixed threshold 0.5. This script reports, in addition, F1 at
the threshold that maximizes F1 on the validation scores, applied to the test scores. It
reads val_pred.npy, test_pred.npy and
metrics.json from each run folder written by main_transxion_ddp.py and does no training.
Before reporting, it checks that F1 at 0.5 recomputed from the saved predictions equals the
value in metrics.json, which confirms that predictions and labels are in the same row order.

Usage (from the repository root):
    python relgt/transxion/tune_f1_threshold.py
    python relgt/transxion/tune_f1_threshold.py --runs 'runs/transxion/transxion-entract-seed*'

Labels are rebuilt from the TransXion files with the split of TRANSXION_SPLIT (60/20/20 when
unset), so the split must be the one the runs were trained with.
"""
import argparse, glob, json, os, re, sys
import statistics as st
from collections import defaultdict

import numpy as np
from sklearn.metrics import precision_recall_curve, f1_score, precision_score, recall_score

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(THIS_DIR))
sys.path.insert(0, THIS_DIR)
from transxion_relbench import TransXionDataset, TransXionFraudTask  # noqa: E402


def load_labels(data_dir, cache_dir=None):
    """Validation and test labels, in the row order of the saved prediction arrays."""
    ds = TransXionDataset(data_dir=data_dir, cache_dir=cache_dir, max_transactions=None)
    task = TransXionFraudTask(ds)
    val_y = task.get_table("val").df["is_laundering"].to_numpy().astype(int)
    test_y = task.get_table("test", mask_input_cols=False).df["is_laundering"].to_numpy().astype(int)
    return val_y, test_y


def tuned_f1(val_y, val_pred, test_y, test_pred):
    """t* = argmax of F1 on validation; returns (t*, val F1 at t*, test F1, precision, recall at t*)."""
    p, r, thr = precision_recall_curve(val_y, val_pred)
    f1 = 2 * p * r / (p + r + 1e-12)
    i = int(np.nanargmax(f1[:-1]))  # the last point of the curve has no threshold
    t = float(thr[i])
    yb = (test_pred >= t).astype(int)
    return (t, float(f1[i]), f1_score(test_y, yb, zero_division=0),
            precision_score(test_y, yb, zero_division=0), recall_score(test_y, yb, zero_division=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=os.path.join(REPO, "runs", "transxion", "*-seed*"),
                    help="glob of run folders (default: runs/transxion/*-seed*)")
    ap.add_argument("--data_dir", default=os.path.join(REPO, "TransXion", "data"))
    ap.add_argument("--cache_dir", default=None,
                    help="optional RelBench database cache; by default the database is rebuilt in memory")
    args = ap.parse_args()

    val_y, test_y = load_labels(args.data_dir, args.cache_dir)
    print(f"labels: val N={len(val_y)} P={val_y.sum()} | test N={len(test_y)} P={test_y.sum()}")

    rows = defaultdict(list)  # run name without the seed -> one tuple per seed
    aligned = True
    for d in sorted(glob.glob(args.runs)):
        vp, tp, mj = (os.path.join(d, f) for f in ("val_pred.npy", "test_pred.npy", "metrics.json"))
        if not all(os.path.exists(x) for x in (vp, tp, mj)):
            continue
        m = re.match(r"(.+)-seed(\d+)$", os.path.basename(os.path.normpath(d)))
        if not m:
            continue
        name, seed = m.group(1), int(m.group(2))
        vpred, tpred = np.load(vp), np.load(tp)
        if len(vpred) != len(val_y) or len(tpred) != len(test_y):
            print(f"skip {d}: {len(vpred)} / {len(tpred)} predictions do not match the label tables")
            continue
        f1_05 = f1_score(test_y, (tpred >= 0.5).astype(int), zero_division=0)
        ref = json.load(open(mj))["test_metrics"]["f1"]
        ok = abs(f1_05 - ref) < 1e-4
        aligned &= ok
        t, _vf, tf, _pr, _rc = tuned_f1(val_y, vpred, test_y, tpred)
        rows[name].append((seed, f1_05, t, tf))

    if not rows:
        print(f"no run folders with val_pred.npy, test_pred.npy and metrics.json match {args.runs}")
        return
    print(f"\nrow-order check (F1 at 0.5 recomputed == metrics.json): {'OK' if aligned else 'MISMATCH'}")
    ms = lambda x: (sum(x) / len(x), st.stdev(x) if len(x) > 1 else 0.0)
    print(f"\n{'run':40s} {'seeds':>5} {'F1 at 0.5':>15} {'F1 at t*':>15} {'median t*':>10}")
    for name, rs in sorted(rows.items()):
        m05, s05 = ms([x[1] for x in rs]); mt, stt = ms([x[3] for x in rs])
        print(f"{name:40s} {len(rs):>5} {m05:.3f}±{s05:.3f}     {mt:.3f}±{stt:.3f} {st.median([x[2] for x in rs]):>10.3f}")


if __name__ == "__main__":
    main()
