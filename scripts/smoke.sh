#!/usr/bin/env bash
# Two-minute end-to-end check on a 20,000-transaction subset of TransXion: data loading, the
# rel-transxion conversion, token precompute, one short training epoch and evaluation.
# The numbers it prints are meaningless; it only proves that the pipeline runs.
#
# Usage:  bash scripts/smoke.sh            (DATA_DIR defaults to <repo>/TransXion/data)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DATA_DIR="${DATA_DIR:-${ROOT}/TransXion/data}"
export DATASET=transxion TRANSXION_SPLIT="0.6,0.2,0.2"
export OUT_DIR="${ROOT}/runs/smoke" LOG_DIR="${ROOT}/runs/logs" CACHE_DIR="${ROOT}/runs/cache/smoke"

MAX_TRANSACTIONS=20000 EPOCHS=1 MAX_STEPS_PER_EPOCH=30 NUM_NEIGHBORS=50 \
SAMPLE_STRATEGY=edge_agg_full_sided_2hop AGG_LEVEL=two USE_PROFILE=1 \
NUM_LAYERS=2 CHANNELS=64 NUM_CENTROIDS=64 BATCH_SIZE=32 GT_CONV_TYPE=full \
NO_TEXT_EMBEDDER=1 NUM_WORKERS=4 \
RUN_NAME=smoke bash "${ROOT}/relgt/transxion/run_transxion.sh"

echo "smoke OK -> ${OUT_DIR}/smoke/metrics.json"
