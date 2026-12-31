#!/usr/bin/env bash
# Evaluate a StageVLN checkpoint on R2R-CE or RxR-CE.
#
#   BENCHMARK=r2r bash scripts/eval.sh                       # all visible GPUs
#   BENCHMARK=rxr NPROC_PER_NODE=4 bash scripts/eval.sh
#   BENCHMARK=r2r NPROC_PER_NODE=1 bash scripts/eval.sh --scene_ids zsNo4HB9uLZ --max_episodes_per_scene 2
#
# Environment variables (defaults in brackets):
#   MODEL_PATH      [checkpoints/StageVLN]  local checkpoint directory
#   BENCHMARK       [r2r]                   r2r or rxr
#   EVAL_SPLIT      [val_unseen]
#   CONFIG          [config/vln_${BENCHMARK}.yaml]
#   OUTPUT_PATH     [results/stagevln_${BENCHMARK}_${EVAL_SPLIT}]
#   NPROC_PER_NODE  [number of visible GPUs] one full model replica per GPU
#   SAVE_VIDEO      [0]                     1 renders top-down videos for a fraction of episodes
# Extra arguments are passed to src/evaluation.py. Re-running with the same OUTPUT_PATH
# resumes: episodes already in result.json are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

MODEL_PATH="${MODEL_PATH:-checkpoints/StageVLN}"
BENCHMARK="${BENCHMARK:-r2r}"
EVAL_SPLIT="${EVAL_SPLIT:-val_unseen}"
case "${BENCHMARK}" in
  r2r|rxr) ;;
  *) echo "error: BENCHMARK must be r2r or rxr (got '${BENCHMARK}')" >&2; exit 2 ;;
esac
CONFIG="${CONFIG:-config/vln_${BENCHMARK}.yaml}"
OUTPUT_PATH="${OUTPUT_PATH:-results/stagevln_${BENCHMARK}_${EVAL_SPLIT}}"
if [ -z "${NPROC_PER_NODE:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NPROC_PER_NODE="$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | grep -c .)"
  else
    NPROC_PER_NODE="$(nvidia-smi --list-gpus 2>/dev/null | wc -l)"
  fi
fi
[ "${NPROC_PER_NODE}" -ge 1 ] 2>/dev/null || NPROC_PER_NODE=1
MASTER_PORT="${MASTER_PORT:-$((RANDOM % 1000 + 29000))}"

if [ ! -f "${MODEL_PATH}/config.json" ]; then
  echo "error: no checkpoint at '${MODEL_PATH}' (see README, section 3)." >&2
  exit 2
fi

extra_args=()
if [ "${SAVE_VIDEO:-0}" = "1" ]; then
  extra_args+=(--save_video)
fi

echo "MODEL_PATH=${MODEL_PATH} CONFIG=${CONFIG} EVAL_SPLIT=${EVAL_SPLIT}"
echo "OUTPUT_PATH=${OUTPUT_PATH} NPROC_PER_NODE=${NPROC_PER_NODE}"
mkdir -p "${OUTPUT_PATH}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" src/evaluation.py \
  --model_path "${MODEL_PATH}" \
  --habitat_config_path "${CONFIG}" \
  --eval_split "${EVAL_SPLIT}" \
  --output_path "${OUTPUT_PATH}" \
  ${extra_args[@]+"${extra_args[@]}"} "$@"
