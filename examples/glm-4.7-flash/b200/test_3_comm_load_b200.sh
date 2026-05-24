#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_b200.sh"

ENABLE_RANK_DEDUP_DISPATCH="${ENABLE_RANK_DEDUP_DISPATCH:-0}"
if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" != "0" && "${ENABLE_RANK_DEDUP_DISPATCH}" != "1" ]]; then
    echo "ENABLE_RANK_DEDUP_DISPATCH must be 0 or 1, got: ${ENABLE_RANK_DEDUP_DISPATCH}" >&2
    exit 1
fi

DEDUP_ARG=""
DEDUP_SUFFIX="no_dedup"
if [[ "${ENABLE_RANK_DEDUP_DISPATCH}" == "1" ]]; then
    DEDUP_ARG="--enable-rank-dedup-dispatch"
    DEDUP_SUFFIX="dedup"
fi

run_glm47_b200 \
    "Comm + Load (50 iterations, ${DEDUP_SUFFIX})" \
    "test_3_comm_load_b200_${DEDUP_SUFFIX}" \
    "glm47_b200_comm_load" \
    "${MASTER_PORT:-29512}" \
    "--expert-replication-factor 2 --gpu-router-mode comm_load --dispatch-alpha 3.061243e-05 --dispatch-beta 3.082963e-12 --comp-coeff 2.323653e-07 ${DEDUP_ARG}"
