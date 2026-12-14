#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELGT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATA_DIR="${DATA_DIR:-${RELGT_DIR}/../TransXion/data}"
GPU_IDS="${GPU_IDS:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29541}"
RUN_NAME="${RUN_NAME:-transxion-relgt-$(date +%Y%m%d-%H%M%S)}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
CACHE_DIR="${CACHE_DIR:-${SCRIPT_DIR}/cache}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/results}"

mkdir -p "${LOG_DIR}" "${CACHE_DIR}" "${OUT_DIR}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

cd "${RELGT_DIR}"

# append, so that a retry does not erase the log of the failed attempt
{ echo; echo "==================== $(date '+%F %T') ===================="; } >> "${LOG_FILE}"
echo "Run name: ${RUN_NAME}" | tee -a "${LOG_FILE}"
echo "Data dir: ${DATA_DIR}" | tee -a "${LOG_FILE}"
echo "Cache dir: ${CACHE_DIR}" | tee -a "${LOG_FILE}"
echo "Out dir: ${OUT_DIR}" | tee -a "${LOG_FILE}"
echo "GPUs: ${GPU_IDS}" | tee -a "${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${GPU_IDS}" torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  transxion/main_transxion_ddp.py \
  --data_dir "${DATA_DIR}" \
  --dataset "${DATASET:-transxion}" \
  --relbench_dataset "${RELBENCH_DATASET:-rel-avito}" \
  --relbench_task "${RELBENCH_TASK:-searchstream-click}" \
  ${TUNE_METRIC:+--tune_metric "${TUNE_METRIC}"} \
  --cache_dir "${CACHE_DIR}" \
  --out_dir "${OUT_DIR}" \
  --run_name "${RUN_NAME}" \
  --batch_size "${BATCH_SIZE:-64}" \
  --num_neighbors "${NUM_NEIGHBORS:-32}" \
  --sample_strategy "${SAMPLE_STRATEGY:-random_2hop}" \
  --sampling_seed "${SAMPLING_SEED:-0}" \
  --agg_level "${AGG_LEVEL:-none}" \
  --use_profile "${USE_PROFILE:-0}" \
  --num_layers "${NUM_LAYERS:-1}" \
  --channels "${CHANNELS:-128}" \
  --num_heads "${NUM_HEADS:-4}" \
  --gt_conv_type "${GT_CONV_TYPE:-local}" \
  --ablate "${ABLATE:-none}" \
  --num_centroids "${NUM_CENTROIDS:-512}" \
  --max_steps_per_epoch "${MAX_STEPS_PER_EPOCH:-20}" \
  --patience "${PATIENCE:-0}" \
  --num_workers "${NUM_WORKERS:-2}" \
  --train_num_workers "${TRAIN_NUM_WORKERS:--1}" \
  --epochs "${EPOCHS:-1}" \
  --lr "${LR:-0.0001}" \
  --ff_dropout "${FF_DROPOUT:-0.1}" \
  --attn_dropout "${ATTN_DROPOUT:-0.1}" \
  --weight_decay "${WEIGHT_DECAY:-0.00001}" \
  --seed "${SEED:-42}" \
  ${MAX_TRANSACTIONS:+--max_transactions "${MAX_TRANSACTIONS}"} \
  ${NO_TEXT_EMBEDDER:+--no_text_embedder} \
  ${EVAL_ONLY:+--eval_only} \
  2>&1 | tee -a "${LOG_FILE}"

echo "Log saved to ${LOG_FILE}" | tee -a "${LOG_FILE}"
