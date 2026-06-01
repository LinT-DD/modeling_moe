#!/usr/bin/env python3
"""Calibrate dispatch parameters (alpha, beta, comp_coeff) for comm_load mode.

Measures:
  - dispatch_alpha: alltoall fixed latency (seconds per message)
  - dispatch_beta: alltoall per-byte cost (seconds per byte)
  - comp_coeff: expert compute time per token (seconds per token)

These are used in ExpertGPUPlanner to score replica assignments:
  score = max(alpha + beta * volume, comp_coeff * max_rank_load)
"""

import os
import time
import argparse
import numpy as np

import torch
import torch.distributed as dist


def measure_alltoall_latency(ep_group, ep_size, rank, hidden_size=2048, dtype=torch.bfloat16, n_warmup=10, n_iters=50):
    """Measure alltoall communication latency and bandwidth.

    Alltoall sends a different chunk to each rank. For MoE, each rank sends
    tokens destined for each other rank. We measure with varying message sizes.
    """
    device = torch.cuda.current_device()

    # Test with different token counts per rank pair
    token_counts = [1, 4, 16, 64, 128, 256, 512, 1024]
    results = []

    for n_tokens in token_counts:
        # Each rank sends n_tokens to each other rank
        # send_tensor[dst_rank] = chunk of n_tokens * hidden_size elements
        chunk_size = n_tokens * hidden_size
        send_tensor = torch.randn(ep_size, chunk_size, dtype=dtype, device=device)
        recv_tensor = torch.zeros(ep_size, chunk_size, dtype=dtype, device=device)

        # Warmup
        for _ in range(n_warmup):
            dist.all_to_all_single(recv_tensor, send_tensor, group=ep_group)
        torch.cuda.synchronize()

        # Measure
        start = time.perf_counter()
        for _ in range(n_iters):
            dist.all_to_all_single(recv_tensor, send_tensor, group=ep_group)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / n_iters

        bytes_per_chunk = n_tokens * hidden_size * dtype.itemsize
        total_bytes = bytes_per_chunk * (ep_size - 1)  # bytes sent to remote ranks
        total_tokens = n_tokens * (ep_size - 1)  # tokens sent to remote ranks

        results.append({
            'n_tokens_per_rank': n_tokens,
            'total_remote_tokens': total_tokens,
            'total_remote_bytes': total_bytes,
            'elapsed_sec': elapsed,
            'bytes_per_sec': total_bytes / elapsed if elapsed > 0 else 0,
            'tokens_per_sec': total_tokens / elapsed if elapsed > 0 else 0,
        })

        if rank == 0:
            print(f"  tokens/rank={n_tokens:>5d}  remote_tokens={total_tokens:>6d}  "
                  f"remote_bytes={total_bytes:>12d}  latency={elapsed*1000:.3f}ms  "
                  f"bw={total_bytes/elapsed/1e9:.2f} GB/s")

    return results


def measure_expert_compute(hidden_size=2048, ffn_hidden_size=1536, n_iters=100, n_warmup=20):
    """Measure single expert compute time per token using a simple MLP.

    MoE expert = SwiGLU MLP with 3 linear layers:
      gate_proj: hidden_size -> ffn_hidden_size
      up_proj:   hidden_size -> ffn_hidden_size
      down_proj: ffn_hidden_size -> hidden_size
    """
    device = torch.cuda.current_device()
    dtype = torch.bfloat16

    # Simple SwiGLU MLP matching the expert architecture
    gate_proj = torch.nn.Linear(hidden_size, ffn_hidden_size, bias=False, device=device, dtype=dtype)
    up_proj = torch.nn.Linear(hidden_size, ffn_hidden_size, bias=False, device=device, dtype=dtype)
    down_proj = torch.nn.Linear(ffn_hidden_size, hidden_size, bias=False, device=device, dtype=dtype)

    # Typical batch of tokens for one expert
    n_tokens_list = [64, 128, 256, 512, 1024]
    results = []

    for n_tokens in n_tokens_list:
        x = torch.randn(n_tokens, hidden_size, device=device, dtype=dtype)

        # Warmup
        for _ in range(n_warmup):
            y = down_proj(torch.nn.functional.silu(gate_proj(x)) * up_proj(x))
        torch.cuda.synchronize()

        # Measure
        start = time.perf_counter()
        for _ in range(n_iters):
            y = down_proj(torch.nn.functional.silu(gate_proj(x)) * up_proj(x))
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / n_iters

        time_per_token = elapsed / n_tokens
        results.append({
            'n_tokens': n_tokens,
            'elapsed_sec': elapsed,
            'time_per_token_us': time_per_token * 1e6,
        })

        print(f"  tokens={n_tokens:>5d}  total_time={elapsed*1000:.3f}ms  "
              f"per_token={time_per_token*1e6:.3f}us")

    return results


def fit_parameters(alltoall_results, compute_results, ep_size, rank):
    """Fit alpha, beta, comp_coeff from measurements.

    Model: latency = alpha + beta * bytes
    For alltoall, total data sent = tokens_per_rank * hidden_size * dtype_size * (ep_size-1)
    """
    if rank != 0:
        return None, None, None

    # Fit alpha and beta from alltoall results
    # latency = alpha + beta * total_remote_bytes
    bytes_arr = np.array([r['total_remote_bytes'] for r in alltoall_results])
    latency_arr = np.array([r['elapsed_sec'] for r in alltoall_results])

    # Linear regression: latency = alpha + beta * bytes
    A = np.vstack([np.ones(len(bytes_arr)), bytes_arr]).T
    result = np.linalg.lstsq(A, latency_arr, rcond=None)
    alpha_fit = result[0][0]
    beta_fit = result[0][1]

    print(f"\n{'='*60}")
    print(f"Alltoall linear fit: latency = alpha + beta * bytes")
    print(f"  alpha (fixed latency) = {alpha_fit*1e6:.1f} us = {alpha_fit:.6e} s")
    print(f"  beta  (per-byte cost) = {beta_fit*1e9:.4f} ns/byte = {beta_fit:.6e} s/byte")
    print(f"  bandwidth (1/beta)    = {1/beta_fit/1e9:.2f} GB/s")

    # Validate fit
    print(f"\n  Fit validation:")
    for r in alltoall_results:
        predicted = alpha_fit + beta_fit * r['total_remote_bytes']
        actual = r['elapsed_sec']
        err_pct = abs(predicted - actual) / actual * 100
        print(f"    tokens/rank={r['n_tokens_per_rank']:>5d}  "
              f"predicted={predicted*1000:.3f}ms  actual={actual*1000:.3f}ms  "
              f"err={err_pct:.1f}%")

    # comp_coeff: average time per token for expert compute
    # Use the middle measurement (256 tokens) as representative
    mid_idx = len(compute_results) // 2
    comp_coeff = compute_results[mid_idx]['time_per_token_us'] * 1e-6  # seconds per token

    print(f"\nExpert compute:")
    print(f"  comp_coeff (time per token) = {comp_coeff*1e6:.3f} us/token = {comp_coeff:.6e} s/token")

    # Now compute the parameters in the right units for the planner.
    # The planner uses these in the scoring function:
    #   score = max(alpha + beta * volume, comp_coeff * max_rank_load)
    # where volume = token_bytes * total_tokens_for_this_expert
    # and max_rank_load = total tokens on the most loaded rank
    # Both should be in the same time unit (seconds).

    # But the current code uses alpha and beta with different scaling.
    # The per-token version uses:
    #   d = alpha + beta * (msg_count + volume)
    # where msg_count is number of messages and volume is total bytes.
    # So alpha is per-message latency and beta is per-byte cost.

    # For expert-level, we want:
    #   comm_cost = alpha + beta * hidden_size * dtype_size * n_tokens
    #   compute_cost = comp_coeff * max_rank_load
    #   score = max(comm_cost, compute_cost)

    print(f"\n{'='*60}")
    print(f"RECOMMENDED PARAMETERS for --dispatch-alpha, --dispatch-beta, --comp-coeff:")
    print(f"  --dispatch-alpha {alpha_fit:.6e}")
    print(f"  --dispatch-beta  {beta_fit:.6e}")
    print(f"  --comp-coeff     {comp_coeff:.6e}")
    print(f"{'='*60}")

    # Also show what happens with typical values
    hidden_size = 2048
    dtype_size = 2  # bf16
    token_bytes = hidden_size * dtype_size
    n_tokens_avg = 128  # average tokens per expert

    print(f"\nExample scoring with avg_expert_tokens={n_tokens_avg}, hidden={hidden_size}, dtype=bf16:")
    for owner_rank_offset in [0, 1]:  # local vs remote
        if owner_rank_offset == 0:
            comm = 0  # local rank, no communication
        else:
            comm = alpha_fit + beta_fit * token_bytes * n_tokens_avg
        for load in [500, 1000, 1500, 2000]:
            compute = comp_coeff * load
            score = max(comm, compute)
            print(f"  {'LOCAL' if owner_rank_offset==0 else 'REMOTE':6s}  "
                  f"comm={comm*1e6:.1f}us  compute(load={load})={compute*1e6:.1f}us  "
                  f"score={score*1e6:.1f}us  "
                  f"{'-> compute bound' if compute > comm else '-> comm bound'}")

    return alpha_fit, beta_fit, comp_coeff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden-size', type=int, default=2048)
    parser.add_argument('--ffn-hidden-size', type=int, default=1536)
    parser.add_argument('--ep-size', type=int, default=8)
    args = parser.parse_args()

    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)

    assert world_size == args.ep_size, f"Need exactly {args.ep_size} ranks, got {world_size}"

    ep_group = dist.group.WORLD

    if rank == 0:
        print(f"Calibrating dispatch parameters on {world_size} GPUs")
        print(f"  hidden_size={args.hidden_size}, ffn_hidden_size={args.ffn_hidden_size}")
        print()
        print("=" * 60)
        print("Step 1: Measuring alltoall communication cost")
        print("=" * 60)

    dist.barrier()
    alltoall_results = measure_alltoall_latency(
        ep_group, args.ep_size, rank,
        hidden_size=args.hidden_size,
    )

    if rank == 0:
        print()
        print("=" * 60)
        print("Step 2: Measuring expert compute time")
        print("=" * 60)

    dist.barrier()
    compute_results = measure_expert_compute(
        hidden_size=args.hidden_size,
        ffn_hidden_size=args.ffn_hidden_size,
    )

    if rank == 0:
        print()

    dist.barrier()
    alpha, beta, comp_coeff = fit_parameters(alltoall_results, compute_results, args.ep_size, rank)

    dist.destroy_process_group()


if __name__ == '__main__':
    main()