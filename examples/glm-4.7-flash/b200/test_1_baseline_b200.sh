#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_b200.sh"

run_glm47_b200 \
    "Expert Replication Only (50 iterations)" \
    "test_1_baseline_b200" \
    "glm47_b200_replication_only" \
    "${MASTER_PORT:-29510}" \
    "--expert-replication-factor 2 --gpu-router-mode none"
