#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_b200.sh"

run_glm47_b200 \
    "No Replication Baseline (50 iterations)" \
    "test_0_no_replication_b200" \
    "glm47_b200_no_replication" \
    "${MASTER_PORT:-29513}" \
    "--expert-replication-factor 1 --gpu-router-mode none"
