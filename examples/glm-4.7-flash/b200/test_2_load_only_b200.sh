#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_b200.sh"

run_glm47_b200 \
    "Load Only (50 iterations)" \
    "test_2_load_only_b200" \
    "glm47_b200_load_only" \
    "${MASTER_PORT:-29511}" \
    "--expert-replication-factor 2 --gpu-router-mode load_only --dispatch-alpha 0.0 --dispatch-beta 0.0 --comp-coeff 2.323653e-07"
