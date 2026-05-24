#!/bin/bash
# GLM-4.7-Flash H100 Large - Test0: No Replication Baseline

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEST_NAME="test_0_no_replication_large" \
OUTPUT_NAME="glm47_h100_large_no_replication" \
EXPERT_REPLICATION_FACTOR=1 \
GPU_ROUTER_MODE="none" \
DISPATCH_ALPHA=0.0 \
DISPATCH_BETA=0.0 \
COMP_COEFF=1.0 \
MASTER_PORT=${MASTER_PORT:-29609} \
bash "${SCRIPT_DIR}/run_h100_large_common.sh"
