#!/bin/bash
# ==============================================================================
# DeepSeek-V4 with 384 Experts - DD Replica / GPU Router Run
# ==============================================================================
# DD: derived from test_run_deepseek_v4_384experts.sh. The baseline script is
# intentionally left unchanged; use this script for the experimental replica path.
# ==============================================================================

set -e

source /opt/conda/bin/activate megatron 2>/dev/null || echo "Using system Python"

echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda)')"
echo "TE: $(python -c 'import transformer_engine; print(transformer_engine.__version__)' 2>/dev/null || echo 'not found')"

MEGATRON_PATH=${MEGATRON_PATH:-"/ossfs/workspace/muwu/Megatron-LM-core_v0.16.0"}
OUTPUT_PATH=${OUTPUT_PATH:-"/ossfs/workspace/muwu/output/deepseek_v4_384experts_dd"}
mkdir -p ${OUTPUT_PATH}

NNODES=${NNODES:-1}
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
NODE_RANK=${NODE_RANK:-0}
WORLD_SIZE=$((NNODES * NPUS_PER_NODE))

DISTRIBUTED_ARGS="
    --nproc_per_node=${NPUS_PER_NODE}
    --nnodes=${NNODES}
    --node_rank=${NODE_RANK}
    --master_addr=${MASTER_ADDR}
    --master_port=${MASTER_PORT}
"

TP_SIZE=${TP_SIZE:-1}
EP_SIZE=${EP_SIZE:-8}
ETP_SIZE=${ETP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}
EXPERT_REPLICATION_FACTOR=${EXPERT_REPLICATION_FACTOR:-2}
MOE_ROUTER_TOPK=${MOE_ROUTER_TOPK:-6}
NUM_EXPERTS=${NUM_EXPERTS:-384}

fail() {
    printf 'DD DeepSeek-384 preflight failed: %s\n' "$1" >&2
    exit 1
}

is_positive_int() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_nonnegative_int() {
    [[ "$1" =~ ^[0-9]+$ ]]
}

# DD: fail before launching distributed workers when the replicated MoE layout is invalid.
is_positive_int "${NPUS_PER_NODE}" || fail "NPUS_PER_NODE must be a positive integer"
is_positive_int "${NNODES}" || fail "NNODES must be a positive integer"
is_nonnegative_int "${NODE_RANK}" || fail "NODE_RANK must be a non-negative integer"
(( NODE_RANK < NNODES )) || fail "NODE_RANK (${NODE_RANK}) must be smaller than NNODES (${NNODES})"
is_positive_int "${TP_SIZE}" || fail "TP_SIZE must be a positive integer"
is_positive_int "${EP_SIZE}" || fail "EP_SIZE must be a positive integer"
is_positive_int "${ETP_SIZE}" || fail "ETP_SIZE must be a positive integer"
is_positive_int "${PP_SIZE}" || fail "PP_SIZE must be a positive integer"
is_positive_int "${CP_SIZE}" || fail "CP_SIZE must be a positive integer"
is_positive_int "${NUM_EXPERTS}" || fail "NUM_EXPERTS must be a positive integer"
is_positive_int "${MOE_ROUTER_TOPK}" || fail "MOE_ROUTER_TOPK must be a positive integer"
is_positive_int "${EXPERT_REPLICATION_FACTOR}" || fail "EXPERT_REPLICATION_FACTOR must be a positive integer"
(( PP_SIZE == 1 )) || fail "DD replica correctness currently requires PP_SIZE=1"
(( CP_SIZE == 1 )) || fail "This DD 384-expert script currently expects CP_SIZE=1"
(( ETP_SIZE == 1 )) || fail "DD rank dedup currently requires ETP_SIZE=1; ordinary TP may be >1"
(( WORLD_SIZE % TP_SIZE == 0 )) || fail "WORLD_SIZE (${WORLD_SIZE}) must be divisible by TP_SIZE (${TP_SIZE})"
(( WORLD_SIZE % (TP_SIZE * PP_SIZE) == 0 )) || fail "WORLD_SIZE must be divisible by TP_SIZE * PP_SIZE"
(( (WORLD_SIZE / (TP_SIZE * PP_SIZE)) % EP_SIZE == 0 )) || fail "DP group size must be divisible by EP_SIZE"
(( MOE_ROUTER_TOPK <= NUM_EXPERTS )) || fail "MOE_ROUTER_TOPK cannot exceed NUM_EXPERTS"
(( NUM_EXPERTS * EXPERT_REPLICATION_FACTOR >= EP_SIZE )) || fail "NUM_EXPERTS * EXPERT_REPLICATION_FACTOR must cover EP ranks"
(( (NUM_EXPERTS * EXPERT_REPLICATION_FACTOR) % EP_SIZE == 0 )) || fail "NUM_EXPERTS * EXPERT_REPLICATION_FACTOR must be divisible by EP_SIZE"
(( 1024 % 8 == 0 )) || fail "hidden/head config is invalid"
(( 8 % TP_SIZE == 0 )) || fail "num_attention_heads=8 must be divisible by TP_SIZE (${TP_SIZE})"

printf 'DD DeepSeek-384 config: world_size=%s tp=%s etp=%s pp=%s cp=%s ep=%s experts=%s topk=%s replica=%s router=%s\n' \
    "${WORLD_SIZE}" "${TP_SIZE}" "${ETP_SIZE}" "${PP_SIZE}" "${CP_SIZE}" "${EP_SIZE}" \
    "${NUM_EXPERTS}" "${MOE_ROUTER_TOPK}" "${EXPERT_REPLICATION_FACTOR}" \
    "${GPU_ROUTER_MODE:-comm_load}"

if [[ "${DD_DEEPSEEK_384_PREFLIGHT_ONLY:-0}" == "1" ]]; then
    printf 'DD DeepSeek-384 preflight ok\n'
    exit 0
fi

MODEL_ARGS="
    --num-layers 8
    --hidden-size 1024
    --ffn-hidden-size 2816
    --num-attention-heads 8
    --num-query-groups 1
    --kv-channels 128
    --max-position-embeddings 1048576
    --make-vocab-size-divisible-by 3232
    --position-embedding-type rope
    --rotary-base 10000
    --normalization RMSNorm
    --norm-epsilon 1e-6
    --swiglu
    --untie-embeddings-and-output-weights
    --disable-bias-linear
    --init-method-std 0.02
    --multi-latent-attention
    --q-lora-rank 1536
    --kv-lora-rank 512
    --qk-head-dim 128
    --qk-pos-emb-head-dim 64
    --v-head-dim 128
    --qk-layernorm
    --rotary-scaling-factor 16
    --mscale 1.0
    --mscale-all-dim 1.0
    --num-experts ${NUM_EXPERTS}
    --moe-layer-freq "[0]*4+[1]*4"
    --moe-ffn-hidden-size 1024
    --moe-shared-expert-intermediate-size 1024
    --moe-router-topk ${MOE_ROUTER_TOPK}
    --moe-router-topk-scaling-factor 2.5
    --moe-router-load-balancing-type seq_aux_loss
    --moe-aux-loss-coeff 1e-4
    --moe-router-score-function sigmoid
    --moe-router-enable-expert-bias
    --moe-router-bias-update-rate 1e-3
    --moe-router-pre-softmax
    --moe-router-dtype fp32
    --moe-router-num-groups 16
    --moe-router-group-topk 2
    --moe-token-dispatcher-type alltoall
    --moe-token-drop-policy probs
    --moe-grouped-gemm
    --enable-gpu-router
    --expert-replication-factor ${EXPERT_REPLICATION_FACTOR}
    --gpu-router-mode ${GPU_ROUTER_MODE:-comm_load}
    --dispatch-alpha ${DISPATCH_ALPHA:-0.05763804851329956}
    --dispatch-beta ${DISPATCH_BETA:-8.518401637300705e-09}
    --comp-coeff ${COMP_COEFF:-1.3222685295768413e-05}
    --mtp-num-layers 1
    --mtp-loss-scaling-factor 0.1
    --attention-dropout 0.0
    --hidden-dropout 0.0
"

TRAINING_ARGS="
    --micro-batch-size 1
    --global-batch-size 8
    --train-samples 10000
    --seq-length 2048
    --tokenizer-type NullTokenizer
    --vocab-size 129280
    --mock-data
    --split 99,1,0
    --optimizer adam
    --adam-beta1 0.9
    --adam-beta2 0.95
    --adam-eps 1e-8
    --lr 3.7e-4
    --min-lr 3.7e-5
    --lr-warmup-init 3.7e-5
    --lr-decay-style cosine
    --lr-warmup-samples 1000
    --lr-decay-samples 8000
    --weight-decay 0.1
    --clip-grad 1.0
    --bf16
    --tensor-model-parallel-size ${TP_SIZE}
    --expert-model-parallel-size ${EP_SIZE}
    --expert-tensor-parallel-size ${ETP_SIZE}
    --pipeline-model-parallel-size ${PP_SIZE}
    --context-parallel-size ${CP_SIZE}
    --use-distributed-optimizer
    --recompute-granularity selective
    --moe-layer-recompute
    --save ${OUTPUT_PATH}/checkpoints
    --save-interval 1000
    --no-save-optim
    --auto-detect-ckpt-format
    --eval-iters 10
    --eval-interval 500
    --log-interval 10
    --log-throughput
    --tensorboard-dir ${OUTPUT_PATH}/tensorboard
    --logging-level 40
    --use-mcore-models
    --use-flash-attn
    --no-masked-softmax-fusion
    --no-rope-fusion
    --manual-gc
    --manual-gc-interval 10
    --no-check-for-nan-in-loss-and-grad
    --num-workers 2
    --no-create-attention-mask-in-dataloader
    --distributed-timeout-minutes 5
    --enable-experimental
"

if [[ -n "${LOAD_PATH:-}" ]]; then
    TRAINING_ARGS="${TRAINING_ARGS} --load ${LOAD_PATH}"
fi

cd ${MEGATRON_PATH}
export PYTHONPATH=${MEGATRON_PATH}:${PYTHONPATH}

echo "=============================================="
echo "DeepSeek-V4 with 384 Experts DD"
echo "=============================================="
echo "GPUs: ${NNODES}x${NPUS_PER_NODE}=$[NNODES*NPUS_PER_NODE]"
echo "Parallel: TP=${TP_SIZE}, ETP=${ETP_SIZE}, EP=${EP_SIZE}, PP=${PP_SIZE}, CP=${CP_SIZE}"
echo "Base experts per EP rank: $[NUM_EXPERTS/EP_SIZE]"
echo "Logical experts per EP rank with replicas: $[(NUM_EXPERTS*EXPERT_REPLICATION_FACTOR)/EP_SIZE]"
echo "Model: 8 layers, 1024 hidden, ${NUM_EXPERTS} base experts, replica=${EXPERT_REPLICATION_FACTOR}"
echo "MoE: topk=${MOE_ROUTER_TOPK}, scaling=2.5, ffn=1024"
echo "MLA: q_lora=1536, kv_lora=512"
echo "DD: gpu_router=${GPU_ROUTER_MODE:-comm_load}, shared expert overlap disabled"
echo "=============================================="

python -m torch.distributed.run ${DISTRIBUTED_ARGS} pretrain_gpt.py ${MODEL_ARGS} ${TRAINING_ARGS}
