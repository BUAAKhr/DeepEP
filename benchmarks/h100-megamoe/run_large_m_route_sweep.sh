#!/usr/bin/env bash
set -euo pipefail

# Reusable GLM5/H100 MegaMoE large-M route sweep.
#
# Required:
#   DEEPGEMM_ROOT=/path/to/DeepGEMM_pr352
#
# Optional:
#   PYTHON=python3
#   NUM_PROCESSES=8
#   TOKEN_LIST="2048 4096 8192"
#   COMPARE_ROUTES="current_auto,large_m_grouped_epw16,large_m_grouped,large_m_grouped_dense"
#   ROUTING_MODE=balanced-shuffled
#   NUM_BENCH_TESTS=20
#   NUM_WARMUP=3
#   NUM_REPEAT=10
#   RUN_BASELINE=1

if [[ -z "${DEEPGEMM_ROOT:-}" ]]; then
  echo "DEEPGEMM_ROOT must point to the DeepGEMM workspace" >&2
  exit 2
fi

PYTHON_BIN="${PYTHON:-python3}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
TOKEN_LIST="${TOKEN_LIST:-2048 4096 8192}"
COMPARE_ROUTES="${COMPARE_ROUTES:-current_auto,large_m_grouped_epw16,large_m_grouped,large_m_grouped_dense}"
ROUTING_MODE="${ROUTING_MODE:-balanced-shuffled}"
NUM_BENCH_TESTS="${NUM_BENCH_TESTS:-20}"
NUM_WARMUP="${NUM_WARMUP:-3}"
NUM_REPEAT="${NUM_REPEAT:-10}"
RUN_BASELINE="${RUN_BASELINE:-1}"

COMMON_ARGS=(
  --num-processes "${NUM_PROCESSES}"
  --hidden 6144
  --intermediate-hidden 2048
  --num-experts 256
  --num-topk 8
  --routing-mode "${ROUTING_MODE}"
  --route current_auto
  --compare-routes "${COMPARE_ROUTES}"
  --check-output-diff 1
  --num-bench-tests "${NUM_BENCH_TESTS}"
  --num-warmup "${NUM_WARMUP}"
  --num-repeat "${NUM_REPEAT}"
)

if [[ "${RUN_BASELINE}" != "0" ]]; then
  COMMON_ARGS+=(--run-baseline --profile-baseline-stages)
fi

cd "${DEEPGEMM_ROOT}"
for tokens in ${TOKEN_LIST}; do
  echo "=== GLM5 H100 MegaMoE large-M sweep: tokens/rank=${tokens} ==="
  "${PYTHON_BIN}" tests/test_mega_moe_hopper.py \
    --num-tokens "${tokens}" \
    --num-max-tokens-per-rank "${tokens}" \
    "${COMMON_ARGS[@]}"
done
