#!/usr/bin/env bash
# TransXion (rel-transxion), 60/20/20 split by row in time order, 3 seeds per arm.
# docs/reproduction.md maps every table row of the papers to its arm.
#
#   ARM=uniform          RelGT, uniform 2-hop sampling                          (random_2hop)
#   ARM=recency          + recency ranking                                      (recent_2hop)
#   ARM=recency-sided    + side balancing                                       (recent+sided_2hop)
#   ARM=sided-bounded    + counterparty bound                                   (edge_agg_full_sided_2hop)
#   ARM=entract          + profile branch, the full model                       (edge_agg_full_sided_2hop, USE_PROFILE=1)
#   ARM=uniform-profile  uniform sampling + profile branch                      (random_2hop_profile)
#
# Every arm shares one configuration, the one selected on validation for the full model
# (docs/transxion-search.md): 4 layers, 128 channels, 4 heads, 4096 global centroids, batch 64,
# lr 1e-4, weight decay 1e-5, dropout 0.1, profile length M=50, K=100 tokens, at most 50,000
# steps per epoch, 50 epochs with early stopping at patience 10 on validation AP, sampling
# seed 0 (so the three model seeds share one token cache), no text embedder.
# sided-bounded and entract share one token cache; it is built once with the profile lists.
#
# Usage:  ARM=entract SEEDS="0 1 2" bash scripts/transxion.sh
#         DATA_DIR=/path/to/TransXion/data  (default: <repo>/TransXion/data)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM="${ARM:?set ARM to one of: uniform recency recency-sided sided-bounded entract uniform-profile}"
SEEDS="${SEEDS:-0 1 2}"

export DATASET=transxion TRANSXION_SPLIT="0.6,0.2,0.2"
export DATA_DIR="${DATA_DIR:-${ROOT}/TransXion/data}"
export NUM_NEIGHBORS=100 EPOCHS="${EPOCHS:-50}" PATIENCE="${PATIENCE:-10}" MAX_STEPS_PER_EPOCH=50000 SAMPLING_SEED=0
export NUM_LAYERS=4 CHANNELS=128 NUM_HEADS=4 NUM_CENTROIDS=4096 BATCH_SIZE=64 LR=1e-4
export FF_DROPOUT=0.1 ATTN_DROPOUT=0.1 WEIGHT_DECAY=0.00001 GT_CONV_TYPE=full
export NO_TEXT_EMBEDDER=1 TUNE_METRIC=average_precision
export NUM_WORKERS="${NUM_WORKERS:-8}" TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-6}"
export RELGT_PRECOMPUTE_WORKERS="${RELGT_PRECOMPUTE_WORKERS:-8}" RELGT_PRECOMPUTE_CHUNK="${RELGT_PRECOMPUTE_CHUNK:-200000}"
export OUT_DIR="${ROOT}/runs/transxion" LOG_DIR="${ROOT}/runs/logs" MASTER_PORT="${MASTER_PORT:-29560}"

case "${ARM}" in
  uniform)         export SAMPLE_STRATEGY=random_2hop              AGG_LEVEL=none USE_PROFILE=0; CACHE_TAG=uniform ;;
  recency)         export SAMPLE_STRATEGY=recent_2hop              AGG_LEVEL=none USE_PROFILE=0; CACHE_TAG=recency ;;
  recency-sided)   export SAMPLE_STRATEGY=recent+sided_2hop        AGG_LEVEL=none USE_PROFILE=0; CACHE_TAG=recency-sided ;;
  sided-bounded)   export SAMPLE_STRATEGY=edge_agg_full_sided_2hop AGG_LEVEL=two  USE_PROFILE=0; CACHE_TAG=construction ;;
  entract)         export SAMPLE_STRATEGY=edge_agg_full_sided_2hop AGG_LEVEL=two  USE_PROFILE=1; CACHE_TAG=construction ;;
  uniform-profile) export SAMPLE_STRATEGY=random_2hop_profile      AGG_LEVEL=none USE_PROFILE=1; CACHE_TAG=uniform-profile ;;
  *) echo "ARM must be one of: uniform recency recency-sided sided-bounded entract uniform-profile" >&2; exit 1 ;;
esac
export CACHE_DIR="${ROOT}/runs/cache/transxion-${CACHE_TAG}-k100"

cache_complete() {
  python3 - "${CACHE_DIR}/tokens/${SAMPLE_STRATEGY}/100" <<'PY'
import sys
try:
    import h5py
    d = sys.argv[1]
    ok = all(bool(h5py.File(f"{d}/{s}.h5", "r").attrs.get("complete", False)) for s in ("train", "val", "test"))
except Exception:
    ok = False
sys.exit(0 if ok else 1)
PY
}

# Build the token cache once. The construction cache is built with the profile lists so that
# the sided-bounded arm and the entract arm read the same tokens.
if ! cache_complete; then
  echo "=== precompute ${SAMPLE_STRATEGY} -> ${CACHE_DIR}"
  RELGT_PRECOMPUTE_ONLY=1 USE_PROFILE=1 RUN_NAME="precompute-${CACHE_TAG}" SEED=0 \
    bash "${ROOT}/relgt/transxion/run_transxion.sh"
  cache_complete || { echo "precompute failed: ${CACHE_DIR}" >&2; exit 1; }
fi

for SEED in ${SEEDS}; do
  RUN="transxion-${ARM}-seed${SEED}"
  if [[ -f "${OUT_DIR}/${RUN}/metrics.json" ]]; then echo "skip ${RUN} (done)"; continue; fi
  echo "=== ${RUN} ($(date '+%F %T'))"
  RUN_NAME="${RUN}" SEED="${SEED}" bash "${ROOT}/relgt/transxion/run_transxion.sh"
  [[ -f "${OUT_DIR}/${RUN}/metrics.json" ]] || { echo "FAILED ${RUN}: no metrics.json" >&2; exit 1; }
done

python3 "${ROOT}/scripts/summarize.py" --task transxion
