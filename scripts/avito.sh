#!/usr/bin/env bash
# RelBench v2, rel-avito / searchstream-click (one impression of an ad in a search; parents: the
# user and the ad), 3 seeds per arm. docs/reproduction.md maps every table row of the papers to
# its arm.
#
#   ARM=uniform                RelGT, uniform 2-hop sampling                    (random_2hop)
#   ARM=recency-sided          + recency ranking with side balancing, the context
#                              construction selected on validation               (recent+sided_2hop)
#   ARM=uniform-profile        uniform sampling + profile branch                (random_2hop_profile)
#   ARM=entract                recency + side balancing + profile branch,
#                              the full model                                   (recent+sided_2hop_profile)
#   ARM=recency-sided-bounded  the context construction with the counterparty bound, which
#                              validation does not select on this task          (edge_agg_full_sided_2hop)
#
# Shared configuration: 2 layers, 128 channels, 4 heads, 512 centroids, K=100, batch 64,
# lr 1e-4, at most 35,000 steps per epoch, 25 epochs with early stopping at patience 5 on
# validation AP, official RelBench v2 task tables and labels; validation is a 300,000-row
# time-stratified subset used for checkpoint selection only. The user is joined onto the seed row
# through SearchInfo (relgt/transxion/relbench_shim.py), for every model alike.
#
# The first run of each arm precomputes tokens for about 3.4 million seeds (hours, CPU and RAM
# bound: lower RELGT_PRECOMPUTE_WORKERS if the machine runs out of memory). rel-avito downloads
# itself into ~/.cache/relbench on first use.
#
# Usage:  ARM=entract SEEDS="0 1 2" bash scripts/avito.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARM="${ARM:?set ARM (see the header of this script)}"
SEEDS="${SEEDS:-0 1 2}"

export DATASET=relbench RELBENCH_DATASET=rel-avito RELBENCH_TASK=searchstream-click DATA_DIR=unused
export RELBENCH_MAX_SEEDS_VAL=300000 TUNE_METRIC=average_precision
export NUM_NEIGHBORS=100 EPOCHS="${EPOCHS:-25}" PATIENCE="${PATIENCE:-5}" MAX_STEPS_PER_EPOCH=35000 SAMPLING_SEED=0
export NUM_LAYERS=2 CHANNELS=128 NUM_HEADS=4 NUM_CENTROIDS=512 BATCH_SIZE=64 LR=1e-4
export FF_DROPOUT=0.1 ATTN_DROPOUT=0.1 WEIGHT_DECAY=0.00001 GT_CONV_TYPE=full
export NO_TEXT_EMBEDDER=1
export NUM_WORKERS="${NUM_WORKERS:-4}" TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-1}"
export RELGT_PRECOMPUTE_WORKERS="${RELGT_PRECOMPUTE_WORKERS:-6}" RELGT_PRECOMPUTE_CHUNK="${RELGT_PRECOMPUTE_CHUNK:-3000}"
export OUT_DIR="${ROOT}/runs/rel-avito" LOG_DIR="${ROOT}/runs/logs" MASTER_PORT="${MASTER_PORT:-29640}"

case "${ARM}" in
  uniform)               export SAMPLE_STRATEGY=random_2hop               AGG_LEVEL=none USE_PROFILE=0 ;;
  recency-sided)         export SAMPLE_STRATEGY=recent+sided_2hop         AGG_LEVEL=none USE_PROFILE=0 ;;
  uniform-profile)       export SAMPLE_STRATEGY=random_2hop_profile       AGG_LEVEL=none USE_PROFILE=1 ;;
  entract)               export SAMPLE_STRATEGY=recent+sided_2hop_profile AGG_LEVEL=none USE_PROFILE=1 ;;
  recency-sided-bounded) export SAMPLE_STRATEGY=edge_agg_full_sided_2hop  AGG_LEVEL=two  USE_PROFILE=0 ;;
  *) echo "unknown ARM ${ARM}; see the header of scripts/avito.sh" >&2; exit 1 ;;
esac
# One cache per sampler. The materialized RelBench database is shared between caches.
export CACHE_DIR="${ROOT}/runs/cache/rel-avito-${SAMPLE_STRATEGY}-k100"
mkdir -p "${CACHE_DIR}"
for other in "${ROOT}"/runs/cache/rel-avito-*-k100/relbench_db; do
  [[ -d "${other}" && ! -d "${CACHE_DIR}/relbench_db" ]] && cp -rn "${other}" "${CACHE_DIR}/" && break
done

for SEED in ${SEEDS}; do
  RUN="rel-avito-${ARM}-seed${SEED}"
  if [[ -f "${OUT_DIR}/${RUN}/metrics.json" ]]; then echo "skip ${RUN} (done)"; continue; fi
  echo "=== ${RUN} ($(date '+%F %T'))"
  RUN_NAME="${RUN}" SEED="${SEED}" bash "${ROOT}/relgt/transxion/run_transxion.sh"
  [[ -f "${OUT_DIR}/${RUN}/metrics.json" ]] || { echo "FAILED ${RUN}: no metrics.json" >&2; exit 1; }
done

python3 "${ROOT}/scripts/summarize.py" --task rel-avito
