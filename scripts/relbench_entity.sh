#!/usr/bin/env bash
# RelBench v1 entity-level tasks: rel-f1 / driver-position and rel-event / user-attendance,
# 3 seeds per arm. The seed is an entity at a time, so the context construction reduces to
# recency ranking; the four arms form the 2x2 of ranking x profile branch.
# docs/reproduction.md maps every table row of the papers to its arm.
#
#   ARM=uniform          RelGT, uniform 2-hop sampling                      (random_2hop)
#   ARM=recency          + recency ranking                                 (recent_2hop)
#   ARM=uniform-profile  uniform sampling + profile branch                 (random_2hop_profile)
#   ARM=entract          recency ranking + profile branch                  (recent_2hop_profile)
#
# Shared configuration: 2 layers, 128 channels, 4 heads, 512 centroids, K=100, batch 64,
# lr 1e-4, L1 loss, 50 epochs with early stopping at patience 10 on validation MAE, official
# RelBench splits, the full database (relgt/transxion/relbench_shim.py), profile length
# 2M = 100 rows, test predictions clipped to the 2nd-98th percentile of the training labels.
# Data downloads into ~/.cache/relbench on first use.
#
# Usage:  TASK=rel-f1 ARM=entract SEEDS="0 1 2" bash scripts/relbench_entity.sh
#         TASK=rel-event ARM=uniform bash scripts/relbench_entity.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${TASK:?set TASK to rel-f1 or rel-event}"
ARM="${ARM:?set ARM to one of: uniform recency uniform-profile entract}"
SEEDS="${SEEDS:-0 1 2}"

case "${TASK}" in
  rel-f1)    export RELBENCH_DATASET=rel-f1    RELBENCH_TASK=driver-position ;;
  rel-event) export RELBENCH_DATASET=rel-event RELBENCH_TASK=user-attendance ;;
  *) echo "TASK must be rel-f1 or rel-event" >&2; exit 1 ;;
esac
export DATASET=relbench DATA_DIR=unused
export NUM_NEIGHBORS=100 EPOCHS="${EPOCHS:-50}" PATIENCE="${PATIENCE:-10}" MAX_STEPS_PER_EPOCH=200000 SAMPLING_SEED=0
export NUM_LAYERS=2 CHANNELS=128 NUM_HEADS=4 NUM_CENTROIDS=512 BATCH_SIZE=64 LR=1e-4
export FF_DROPOUT=0.1 ATTN_DROPOUT=0.1 WEIGHT_DECAY=0.00001 GT_CONV_TYPE=full
export NO_TEXT_EMBEDDER=1 AGG_LEVEL=none
export NUM_WORKERS="${NUM_WORKERS:-4}" TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-2}"
export RELGT_PRECOMPUTE_WORKERS="${RELGT_PRECOMPUTE_WORKERS:-4}" RELGT_PRECOMPUTE_CHUNK="${RELGT_PRECOMPUTE_CHUNK:-3000}"
export OUT_DIR="${ROOT}/runs/${TASK}" LOG_DIR="${ROOT}/runs/logs" MASTER_PORT="${MASTER_PORT:-29570}"

case "${ARM}" in
  uniform)         export SAMPLE_STRATEGY=random_2hop         USE_PROFILE=0 ;;
  recency)         export SAMPLE_STRATEGY=recent_2hop         USE_PROFILE=0 ;;
  uniform-profile) export SAMPLE_STRATEGY=random_2hop_profile USE_PROFILE=1 ;;
  entract)         export SAMPLE_STRATEGY=recent_2hop_profile USE_PROFILE=1 ;;
  *) echo "ARM must be one of: uniform recency uniform-profile entract" >&2; exit 1 ;;
esac
export CACHE_DIR="${ROOT}/runs/cache/${TASK}-${SAMPLE_STRATEGY}-k100"
mkdir -p "${CACHE_DIR}"
for other in "${ROOT}"/runs/cache/${TASK}-*-k100/relbench_db; do
  [[ -d "${other}" && ! -d "${CACHE_DIR}/relbench_db" ]] && cp -rn "${other}" "${CACHE_DIR}/" && break
done

for SEED in ${SEEDS}; do
  RUN="${TASK}-${ARM}-seed${SEED}"
  if [[ -f "${OUT_DIR}/${RUN}/metrics.json" ]]; then echo "skip ${RUN} (done)"; continue; fi
  echo "=== ${RUN} ($(date '+%F %T'))"
  RUN_NAME="${RUN}" SEED="${SEED}" bash "${ROOT}/relgt/transxion/run_transxion.sh"
  [[ -f "${OUT_DIR}/${RUN}/metrics.json" ]] || { echo "FAILED ${RUN}: no metrics.json" >&2; exit 1; }
done

python3 "${ROOT}/scripts/summarize.py" --task "${TASK}"
