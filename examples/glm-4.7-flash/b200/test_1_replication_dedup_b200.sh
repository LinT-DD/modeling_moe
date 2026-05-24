#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_b200.sh"

run_glm47_b200 \
    "Expert Replication + Rank Dedup (50 iterations)" \
    "test_1_replication_dedup_b200" \
    "glm47_b200_replication_dedup" \
    "${MASTER_PORT:-29514}" \
    "--expert-replication-factor 2 --gpu-router-mode none --enable-rank-dedup-dispatch"
