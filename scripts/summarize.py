#!/usr/bin/env python3
"""Summarize the RelGT runs as the rows of the result tables of the papers.

Reads results/<task>/<arm>-seed<k>/metrics.json (the runs shipped with the repository) and
runs/<task>/<task>-<arm>-seed<k>/metrics.json (runs made with the scripts in scripts/), and
prints one table per task with the mean and sample standard deviation over seeds.

    python scripts/summarize.py                 # every task, test split
    python scripts/summarize.py --task rel-avito
    python scripts/summarize.py --split val     # validation metrics of the selected checkpoints
    python scripts/summarize.py --runs-only     # only the runs/ directory
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# task -> (metric key in metrics.json, printed name, scale, decimals)
METRICS = {
    "transxion": [("average_precision", "AP", 1, 3), ("roc_auc", "AUROC", 1, 3), ("f1", "F1@0.5", 1, 3)],
    "rel-avito": [("roc_auc", "AUROC", 100, 1), ("average_precision", "AP", 1, 4)],
    "rel-f1": [("mae", "MAE", 1, 3), ("rmse", "RMSE", 1, 3), ("r2", "R2", 1, 3)],
    "rel-event": [("mae", "MAE", 1, 3), ("rmse", "RMSE", 1, 3), ("r2", "R2", 1, 3)],
}
# task -> (arm, row label), in table order
ROWS = {
    "transxion": [
        ("uniform", "RelGT, uniform 2-hop"), ("recency", "+ recency"), ("recency-sided", "+ sided"),
        ("sided-bounded", "+ bounded"), ("entract", "+ profile branch (full model)"),
        ("uniform-profile", "uniform 2-hop + profile branch"),
    ],
    "rel-avito": [
        ("uniform", "RelGT, uniform 2-hop"), ("recency-sided", "+ context (recency + sided)"),
        ("uniform-profile", "+ profile branch"), ("entract", "+ both (full model)"),
        ("recency-sided-bounded", "recency + sided + bounded (validation comparison)"),
    ],
    "rel-f1": [("uniform", "RelGT, uniform 2-hop"), ("recency", "+ context (recency)"),
               ("uniform-profile", "+ profile branch"), ("entract", "+ both (full model)")],
    "rel-event": [("uniform", "RelGT, uniform 2-hop"), ("recency", "+ context (recency)"),
                  ("uniform-profile", "+ profile branch"), ("entract", "+ both (full model)")],
}


def collect(task: str, split: str, runs_only: bool) -> dict[str, list[dict]]:
    """arm -> list of metric dicts of the given split, one per seed."""
    found: dict[str, dict[int, dict]] = {}
    patterns = [os.path.join(ROOT, "runs", task, f"{task}-*-seed*", "metrics.json")]
    if not runs_only:
        patterns.append(os.path.join(ROOT, "results", task, "*-seed*", "metrics.json"))
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            name = os.path.basename(os.path.dirname(f))
            m = re.match(rf"(?:{re.escape(task)}-)?(.+)-seed(\d+)$", name)
            if not m:
                continue
            arm, seed = m.group(1), int(m.group(2))
            try:
                metrics = json.load(open(f))[f"{split}_metrics"]
            except (KeyError, ValueError, OSError):
                continue
            found.setdefault(arm, {}).setdefault(seed, metrics)  # runs/ wins over results/ for a seed
    return {arm: [found[arm][s] for s in sorted(found[arm])] for arm in found}


def fmt(values: list[float], scale: float, nd: int) -> str:
    v = [x * scale for x in values]
    if len(v) == 1:
        return f"{v[0]:.{nd}f}"
    return f"{statistics.mean(v):.{nd}f} ± {statistics.stdev(v):.{nd}f}"


def table(task: str, split: str, runs_only: bool) -> str:
    rows = collect(task, split, runs_only)
    if not rows:
        return f"## {task} ({split})\n\n(no runs found)\n"
    cols = METRICS[task]
    out = [f"## {task} ({split})", "", "| Row | arm | n | " + " | ".join(c[1] for c in cols) + " |",
           "|---|---|---|" + "---|" * len(cols)]
    labels = dict(ROWS[task])
    order = [a for a, _ in ROWS[task]] + sorted(a for a in rows if a not in labels)
    for arm in order:
        if arm not in rows:
            continue
        seeds = rows[arm]
        cells = []
        for key, _, scale, nd in cols:
            vals = [s[key] for s in seeds if key in s]
            cells.append(fmt(vals, scale, nd) if vals else "-")
        out.append(f"| {labels.get(arm, arm)} | {arm} | {len(seeds)} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(METRICS), default=None)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--runs-only", action="store_true")
    args = ap.parse_args()
    tasks = [args.task] if args.task else list(METRICS)
    print("\n".join(table(t, args.split, args.runs_only) for t in tasks))


if __name__ == "__main__":
    main()
