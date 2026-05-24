#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_b200.sh"

run_glm47_b200 \
    "Comm + Load Params V1 - Higher comp_coeff" \
    "test_3_comm_load_params_v1_b200" \
    "glm47_b200_comm_load_v1" \
    "${MASTER_PORT:-29515}" \
    "--expert-replication-factor 2 --gpu-router-mode comm_load --dispatch-alpha 1e-5 --dispatch-beta 1e-10 --comp-coeff 1e-5" \
    "iteration.*time per iteration"
