#!/bin/bash
# GLM-4.7-Flash H100 Large - Test1: Expert Replication Only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEST_NAME="test_1_replication_only_large" \
OUTPUT_NAME="glm47_h100_large_replication_only" \
EXPERT_REPLICATION_FACTOR=2 \
GPU_ROUTER_MODE="none" \
DISPATCH_ALPHA=0.0 \
DISPATCH_BETA=0.0 \
COMP_COEFF=1.0 \
MASTER_PORT=${MASTER_PORT:-29610} \
bash "${SCRIPT_DIR}/run_h100_large_common.sh"
