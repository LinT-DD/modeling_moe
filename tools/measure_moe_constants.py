#!/usr/bin/env python

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclass
class FitResult:
    intercept_ms: float
    slope_ms_per_unit: float
    xs: List[float]
    ys_ms: List[float]


@dataclass
class MeasurementResult:
    world_size: int
    rank: int
    device_name: str
    dtype: str
    hidden_size: int
    ffn_hidden_size: int
    comm_fit: FitResult
    compute_fit: FitResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure MoE dispatch/compute constants for later planner use."
    )
    parser.add_argument(
        "--comm-sizes-bytes-per-rank",
        type=str,
        default="4096,16384,65536,262144,1048576",
        help="Comma-separated bytes sent by each rank in one all-to-all benchmark point.",
    )
    parser.add_argument(
        "--compute-token-counts",
        type=str,
        default="32,64,128,256,512,1024",
        help="Comma-separated token counts for local expert MLP compute benchmark.",
    )
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--ffn-hidden-size", type=int, default=11008)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
    )
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--measure-iters", type=int, default=30)
    parser.add_argument(
        "--output",
        type=str,
        default="moe_constants.json",
        help="Path to json output written by rank 0.",
    )
    return parser.parse_args()


def get_dtype(dtype_name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[dtype_name]


def parse_csv_ints(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def init_distributed() -> Tuple[int, int, int]:
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def reduce_max_time_ms(local_ms: float, device: torch.device) -> float:
    value = torch.tensor([local_ms], device=device, dtype=torch.float64)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value.item())


def fit_line(xs: List[float], ys: List[float]) -> FitResult:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        slope = 0.0
    else:
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    intercept = mean_y - slope * mean_x
    return FitResult(intercept_ms=intercept, slope_ms_per_unit=slope, xs=xs, ys_ms=ys)


def benchmark_all_to_all(
    bytes_per_rank_values: List[int], warmup_iters: int, measure_iters: int, device: torch.device
) -> FitResult:
    world_size = dist.get_world_size()
    results_ms = []
    for bytes_per_rank in bytes_per_rank_values:
        total_bytes = bytes_per_rank * world_size
        inp = torch.empty(total_bytes, device=device, dtype=torch.uint8)
        out = torch.empty_like(inp)
        for _ in range(warmup_iters):
            dist.all_to_all_single(out, inp)
        torch.cuda.synchronize(device)
        dist.barrier()
        start = time.perf_counter()
        for _ in range(measure_iters):
            dist.all_to_all_single(out, inp)
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / measure_iters
        elapsed_ms = reduce_max_time_ms(elapsed_ms, device)
        results_ms.append(elapsed_ms)
    return fit_line([float(x) for x in bytes_per_rank_values], results_ms)


def benchmark_local_expert_compute(
    token_counts: List[int],
    hidden_size: int,
    ffn_hidden_size: int,
    dtype: torch.dtype,
    warmup_iters: int,
    measure_iters: int,
    device: torch.device,
) -> FitResult:
    torch.manual_seed(1234)
    w1 = torch.randn(hidden_size, ffn_hidden_size, device=device, dtype=dtype)
    w2 = torch.randn(ffn_hidden_size, hidden_size, device=device, dtype=dtype)
    results_ms = []
    for num_tokens in token_counts:
        x = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype)
        for _ in range(warmup_iters):
            y = F.silu(x @ w1)
            z = y @ w2
            del z
        torch.cuda.synchronize(device)
        dist.barrier()
        start = time.perf_counter()
        for _ in range(measure_iters):
            y = F.silu(x @ w1)
            z = y @ w2
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0 / measure_iters
        elapsed_ms = reduce_max_time_ms(elapsed_ms, device)
        results_ms.append(elapsed_ms)
        del x, y, z
    return fit_line([float(x) for x in token_counts], results_ms)


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank = init_distributed()
    device = torch.device("cuda", local_rank)
    dtype = get_dtype(args.dtype)

    comm_sizes = parse_csv_ints(args.comm_sizes_bytes_per_rank)
    token_counts = parse_csv_ints(args.compute_token_counts)

    comm_fit = benchmark_all_to_all(
        comm_sizes,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters,
        device=device,
    )
    compute_fit = benchmark_local_expert_compute(
        token_counts,
        hidden_size=args.hidden_size,
        ffn_hidden_size=args.ffn_hidden_size,
        dtype=dtype,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters,
        device=device,
    )

    result = MeasurementResult(
        world_size=world_size,
        rank=rank,
        device_name=torch.cuda.get_device_name(device),
        dtype=args.dtype,
        hidden_size=args.hidden_size,
        ffn_hidden_size=args.ffn_hidden_size,
        comm_fit=comm_fit,
        compute_fit=compute_fit,
    )

    if rank == 0:
        payload = asdict(result)
        with open(args.output, "w", encoding="utf-8") as fout:
            json.dump(payload, fout, indent=2)
        print(json.dumps(payload, indent=2))

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
