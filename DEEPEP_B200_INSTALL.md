# DeepEP B200 Integration Notes

Megatron-LM has been integrated with DeepEP for the B200 GLM-4.7-Flash MoE experiments. When `--enable-rank-dedup-dispatch` is set, the MoE layer selects `MoEFlexTokenDispatcher`, which uses Megatron's `fused_a2a.py` wrapper and DeepEP `Buffer` for fused MoE dispatch/combine.

This is different from the older in-Megatron `MoEAlltoAllTokenDispatcher` rank-dedup branch. The old branch emits `[DEDUP]` logs and runs explicit build/expand/reduce/restore code. The DeepEP path does not enter that branch; it performs rank-level token consolidation inside DeepEP's dispatch layout and fused communication path.

## What DeepEP Is Used For

DeepEP replaces the vanilla NCCL all-to-all token dispatcher with a fused MoE communication path:

```text
router topk
-> DeepEP get_dispatch_layout
-> DeepEP fused dispatch
-> grouped GEMM experts
-> DeepEP fused combine
```

The useful property for top-k MoE is rank-level hidden-state deduplication: if one token's multiple top-k experts are located on the same target rank, DeepEP only needs to send that token hidden state once to that rank. The receiver still has `recv_topk_idx` metadata to fan the token out to the local experts.

## How Megatron Is Wired To DeepEP

The integration points are:

```text
--enable-rank-dedup-dispatch
-> megatron/core/transformer/moe/moe_layer.py
-> MoEFlexTokenDispatcher
-> _DeepepManager
-> megatron/core/transformer/moe/fused_a2a.py
-> deep_ep.Buffer
```

The training scripts use:

```bash
--moe-token-dispatcher-type alltoall \
--enable-rank-dedup-dispatch \
```

The `real_glm/test_ep4_dedup_on.sh` and `real_glm/test_ep8_dedup_on.sh` scripts verify before training that:

```text
DeepEP imports successfully
Megatron HAVE_DEEP_EP: True
```

## Communication Dedup Result

The following result was measured for EP=4 with `local_tokens=2048`, `topk=4`, and no dropped top-k slots.

| Metric | dedup_off | dedup_on | Explanation |
|---|---:|---:|---|
| `expert_level_sends` | 8192 | 8192 | `local_tokens(2048) * topk(4)`. Both are equal because every top-k slot is valid and no slot is masked. |
| Actual sent token copies | 8192 | 5723 | DeepEP rank-level dispatch deduplicates token hidden sends by target rank. |
| Per-rank sum | `8192 = 2108+1739+2535+1810` | `5723 = 1505+1313+1591+1314` | The per-rank counts sum to the measured totals. |
| Savings | 0% | 30.1% | `1 - 5723 / 8192`. |

The pre-dedup count is:

```python
expert_level_sends = (token_indices != -1).sum().item()
# 2048 tokens * 4 topk slots = 8192
```

This counts every `(token, expert)` pair. `token_indices` has shape `[num_tokens, topk]`, and `-1` would mean a dropped slot. In this run there were no dropped slots, so the count is exactly `2048 * 4`.

The post-dedup count is:

```python
rank_level_sends = num_tokens_per_rank.sum().item()
# num_tokens_per_rank comes from DeepEP buffer.get_dispatch_layout()
```

`num_tokens_per_rank[i]` means how many unique token hidden states this rank sends to target rank `i`. If a token has several top-k experts on the same target rank, DeepEP sends the hidden state once and uses routing metadata on the receiver side.

Derived metrics:

```text
avg_ranks_per_token = 5723 / 2048 = 2.794
savings = 1 - 5723 / 8192 = 30.1%
```

So an average local token is sent to `2.794` different ranks instead of `4` expert slots. The remaining `1.206` sends per token are removed by rank-level deduplication.

Uniform-routing expectation for EP=4:

```text
experts per rank = 64 / 4 = 16
P(a target rank is missed by all 4 topk choices) = (3/4)^4 = 0.316
P(a target rank is hit at least once) = 1 - 0.316 = 0.684
expected distinct target ranks per token = 4 * 0.684 = 2.74
expected savings = 1 - 2.74 / 4 = 31.5%
```

Observed `2.794` ranks/token and `30.1%` savings are close to the uniform-routing expectation of `2.74` ranks/token and `31.5%` savings. The slight difference indicates the real GLM router is a bit more spread out than the idealized uniform estimate.

If wall-clock time is similar between `dedup_off` and `dedup_on`, the likely reason is that communication is not the dominant bottleneck at this batch/model scale. The communication volume is reduced, but the end-to-end iteration also includes router, layout, grouped GEMM, attention, MTP, optimizer, recompute, and framework overhead.

## Install Notes

This records the working DeepEP installation flow for the `megatron-b200` conda environment.

## Paths

Use these paths on the B200 server:

```bash
MEGATRON_DIR=/ossfs/workspace/Megatron-LM
DEEPEP_DIR=/ossfs/workspace/external-moe-refs/DeepEP
CONDA_ENV=megatron-b200
```

DeepEP source should live at:

```bash
/ossfs/workspace/external-moe-refs/DeepEP
```

## Activate Environment

```bash
conda activate megatron-b200
cd /ossfs/workspace/external-moe-refs/DeepEP
```

Force builds to use the CUDA toolkit from the conda environment, not `/usr/local/cuda`:

```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export CPATH=$CONDA_PREFIX/include:${CPATH:-}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export CUDACXX=$CONDA_PREFIX/bin/nvcc
export NVCC=$CONDA_PREFIX/bin/nvcc
export TORCH_CUDA_ARCH_LIST=10.0
```

Check that the correct `nvcc` is selected and supports B200/SM100:

```bash
which nvcc
nvcc --version
nvcc --list-gpu-arch | grep compute_100
```

Expected `which nvcc`:

```text
/opt/conda/envs/megatron-b200/bin/nvcc
```

## Python Packages

Install DeepEP dependencies in the same conda env used for training:

```bash
pip install nvidia-nvshmem-cu12
pip install "nvidia-nccl-cu12>=2.30.4" --no-deps
```

If linking cannot find NCCL, also export:

```bash
export LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
```

Adjust `python3.12` if the environment Python version changes.

## Source Patches

The current DeepEP source may need these patches on the B200 server.

### 1. `SYS_pidfd_open/getfd` Compatibility

Edit:

```bash
vim csrc/kernels/backend/symmetric.hpp
```

After:

```cpp
#include <unistd.h>
#include <sys/syscall.h>
```

Add:

```cpp
#if defined(__x86_64__)
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif
#endif
```

### 2. Disable Legacy NVSHMEM Internode Kernels

`nvcc 12.8 + sm_100` can hit an internal compiler error in DeepEP legacy NVSHMEM internode kernels. Disable those sources.

Edit:

```bash
vim setup.py
```

Comment out the NVSHMEM source/link block:

```python
# sources.extend(['csrc/kernels/legacy/internode.cu', 'csrc/kernels/legacy/internode_ll.cu', 'csrc/kernels/backend/nvshmem.cu'])
# include_dirs.extend([f'{nvshmem_root_dir}/include'])
# library_dirs.extend([f'{nvshmem_root_dir}/lib'])
# nvcc_dlink.extend(['-dlink', f'-L{nvshmem_root_dir}/lib', '-lnvshmem_device'])
# nvshmem_host_lib = get_nvshmem_host_lib_name(nvshmem_root_dir)
# extra_link_args.extend([f'-l:{nvshmem_host_lib}', '-l:libnvshmem_device.a', f'-Wl,-rpath,{nvshmem_root_dir}/lib'])
```

Keep NCCL enabled, and ensure NCCL lib dir is added:

```python
sources.extend(['csrc/kernels/backend/nccl.cu'])
include_dirs.extend([f'{nccl_root_dir}/include'])
library_dirs.extend([f'{nccl_root_dir}/lib'])
nccl_lib = get_nccl_lib_name(nccl_root_dir)
extra_link_args.extend([f'-l:{nccl_lib}', f'-Wl,-rpath,{nccl_root_dir}/lib'])
```

The important added line is:

```python
library_dirs.extend([f'{nccl_root_dir}/lib'])
```

### 3. Replace Unsupported `cudaMemcpyBatchAsync`

If build fails with:

```text
cudaMemcpyAttributes was not declared
cudaMemcpyBatchAsync was not declared
```

Edit:

```bash
vim csrc/elastic/buffer.hpp
```

Replace the batch copy block around the all-gather path:

```cpp
cudaMemcpyAttributes attrs = {
    .srcAccessOrder = cudaMemcpySrcAccessOrderStream,
    .flags = cudaMemcpyFlagPreferOverlapWithCompute
};
#if defined(CUDART_VERSION) and CUDART_VERSION >= 13000
CUDA_RUNTIME_CHECK(cudaMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), num_copies, attrs, comm_stream));
#else
CUDA_RUNTIME_CHECK(cudaMemcpyBatchAsync(dst_ptrs.data(), src_ptrs.data(), sizes.data(), num_copies, attrs, nullptr, comm_stream));
#endif
```

With:

```cpp
for (int i = 0; i < count; ++i) {
    CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
        dst_ptrs[i],
        src_ptrs[i],
        sizes[i],
        cudaMemcpyDeviceToDevice,
        comm_stream));
}
```

Use `count`, not `num_copies`.

### 4. Optional Warning Suppression

If NVSHMEM warnings are noisy, edit `setup.py`:

```python
nvcc_flags = ['-O3', '-Xcompiler', '-O3', '--extended-lambda', '--diag-suppress=128,2417,3012,3013']
```

## Build DeepEP

```bash
cd /ossfs/workspace/external-moe-refs/DeepEP
rm -rf build deep_ep.egg-info

export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export CPATH=$CONDA_PREFIX/include:${CPATH:-}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export CUDACXX=$CONDA_PREFIX/bin/nvcc
export NVCC=$CONDA_PREFIX/bin/nvcc
export TORCH_CUDA_ARCH_LIST=10.0
export LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH

MAX_JOBS=1 pip install -v --no-build-isolation .
```

After the first successful build, `MAX_JOBS=1` is not required, but it keeps errors readable.

## Verify Install

```bash
python - <<'PY'
import torch
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('device', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

import deep_ep
from deep_ep import Buffer
print('deep_ep', deep_ep.__version__)
print('Buffer', Buffer)
PY
```

Expected:

```text
deep_ep 2.0.0
Buffer <class 'deep_ep.buffers.legacy.Buffer'>
```

## Megatron Compatibility Patch

Newer DeepEP exposes `EventOverlap` from `deep_ep.utils.event`, while some Megatron code imports it from `deep_ep.utils`.

Patch:

```bash
vim /ossfs/workspace/Megatron-LM/megatron/core/transformer/moe/fused_a2a.py
```

Use:

```python
try:
    from deep_ep import Buffer
    try:
        from deep_ep.utils import EventHandle, EventOverlap
    except ImportError:
        from deep_ep.utils.event import EventHandle, EventOverlap

    HAVE_DEEP_EP = True
except ImportError:
    HAVE_DEEP_EP = False
```

Verify Megatron sees DeepEP:

```bash
cd /ossfs/workspace/Megatron-LM
python - <<'PY'
from megatron.core.transformer.moe import fused_a2a
print('HAVE_DEEP_EP', fused_a2a.HAVE_DEEP_EP)
PY
```

Expected:

```text
HAVE_DEEP_EP True
```

## Training Script Change

In the GLM training script, keep all-to-all dispatcher and enable the new path:

```bash
--moe-token-dispatcher-type alltoall \
--enable-rank-dedup-dispatch \
```

Recommended first run:

```bash
--train-iters 20 \
--log-interval 1 \
```

Then run the normal script.

## After Reboot

Usually no reinstall is needed after reboot. Just reactivate env and export runtime paths before training:

```bash
conda activate megatron-b200

export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export CPATH=$CONDA_PREFIX/include:${CPATH:-}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:${LIBRARY_PATH:-}
```

Then verify:

```bash
python - <<'PY'
import deep_ep
from deep_ep import Buffer
print('deep_ep ok', deep_ep.__version__, Buffer)
PY

cd /ossfs/workspace/Megatron-LM
python - <<'PY'
from megatron.core.transformer.moe import fused_a2a
print('HAVE_DEEP_EP', fused_a2a.HAVE_DEEP_EP)
PY
```

## Common Errors

### `Unsupported gpu architecture 'compute_100'`

The build is using the wrong `nvcc`, usually `/usr/local/cuda/bin/nvcc`.

Fix:

```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export CUDACXX=$CONDA_PREFIX/bin/nvcc
export NVCC=$CONDA_PREFIX/bin/nvcc
which nvcc
nvcc --list-gpu-arch | grep compute_100
```

### `SYS_pidfd_open/getfd is undefined`

Apply the `symmetric.hpp` syscall patch above.

### `internal compiler error: Segmentation fault` in NVSHMEM legacy internode

Disable `internode.cu`, `internode_ll.cu`, and `nvshmem.cu` in `setup.py` as shown above.

### `cudaMemcpyBatchAsync was not declared`

Apply the `cudaMemcpyAsync` loop patch in `csrc/elastic/buffer.hpp`.

### `cannot find -l:libnccl.so.2`

Add NCCL lib directory in `setup.py` and/or export `LIBRARY_PATH`:

```bash
export LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
```
