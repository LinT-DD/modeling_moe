#!/usr/bin/env python3
"""Analyze MoE profiling logs from test_profiling_compare.sh.

Usage:
    python3 analyze_profiling.py <output_dir>

Parses log files named profiling_<mode>.log and prints comparison tables.
"""
import argparse
import re
import os
from collections import defaultdict


PHASE_PATTERN = re.compile(
    r"MoE profiling layer=(\d+)\s+"
    r"route=([\d.]+)ms\s+dispatch=([\d.]+)ms\s+"
    r"compute=([\d.]+)ms\s+combine=([\d.]+)ms\s+"
    r"total=([\d.]+)ms"
)

PLANNER_PATTERN = re.compile(
    r"MoE planner layer=(\d+)\s+mode=(\S+)\s+"
    r"rank=(\d+)\s+tokens=(\d+)\s+"
    r"assignments=(\d+)\s+"
    r"rank_loads=\[([^\]]+)\]\s+"
    r"max=(\d+)\s+min=(\d+)\s+imbalance=([\d.]+)\s+"
    r"comm_proxy=([\d.]+)\s+"
    r"volume_proxy=([\d.]+)\s+"
    r"load_proxy=([\d.]+)"
)

ITER_PATTERN = re.compile(
    r"iteration\s+(\d+)/\s*\d+.*elapsed time per iteration \(ms\):\s+([\d.]+)"
)


def parse_log(filepath):
    phases = defaultdict(list)
    planner = defaultdict(list)
    iterations = []

    with open(filepath) as f:
        for line in f:
            m = PHASE_PATTERN.search(line)
            if m:
                layer = int(m.group(1))
                phases[layer].append({
                    "route": float(m.group(2)),
                    "dispatch": float(m.group(3)),
                    "compute": float(m.group(4)),
                    "combine": float(m.group(5)),
                    "total": float(m.group(6)),
                })
            m = PLANNER_PATTERN.search(line)
            if m:
                layer = int(m.group(1))
                planner[layer].append({
                    "mode": m.group(2),
                    "rank": int(m.group(3)),
                    "tokens": int(m.group(4)),
                    "assignments": int(m.group(5)),
                    "rank_loads": [int(x.strip()) for x in m.group(6).split(",")],
                    "max_load": int(m.group(7)),
                    "min_load": int(m.group(8)),
                    "imbalance": float(m.group(9)),
                    "comm_proxy": float(m.group(10)),
                    "volume_proxy": float(m.group(11)),
                    "load_proxy": float(m.group(12)),
                })
            m = ITER_PATTERN.search(line)
            if m:
                iterations.append(float(m.group(2)))

    return phases, planner, iterations


def avg(values):
    if not values:
        return 0.0
    # Skip warmup (first 5) and GC spikes (>2x median)
    if len(values) > 10:
        values = sorted(values)[2:-2]  # trim outliers
    return sum(values) / len(values)


def print_comparison(results):
    modes = sorted(results.keys())

    print("\n" + "=" * 100)
    print("MoE Profiling Comparison")
    print("=" * 100)

    # Per-phase timing comparison (averaged across layers)
    print("\n--- Phase Timing (ms, avg across layers, skip warmup) ---")
    header = f"{'Mode':<25} {'Route':>8} {'Dispatch':>10} {'Compute':>10} {'Combine':>10} {'Total':>10}"
    print(header)
    print("-" * len(header))

    for mode in modes:
        phases, _, iters = results[mode]
        if not phases:
            print(f"{mode:<25} (no phase data)")
            continue
        route_avg = avg([p["route"] for ps in phases.values() for p in ps])
        dispatch_avg = avg([p["dispatch"] for ps in phases.values() for p in ps])
        compute_avg = avg([p["compute"] for ps in phases.values() for p in ps])
        combine_avg = avg([p["combine"] for ps in phases.values() for p in ps])
        total_avg = avg([p["total"] for ps in phases.values() for p in ps])
        print(f"{mode:<25} {route_avg:>8.3f} {dispatch_avg:>10.3f} {compute_avg:>10.3f} {combine_avg:>10.3f} {total_avg:>10.3f}")

    # Iteration time
    print("\n--- Iteration Time (ms, stable avg, skip first 5 iters) ---")
    for mode in modes:
        _, _, iters = results[mode]
        if iters:
            stable = sorted(iters[5:])[1:-1] if len(iters) > 10 else iters
            print(f"  {mode:<23} avg={avg(stable):.1f}ms  min={min(stable):.1f}ms  max={max(stable):.1f}ms")

    # Planner stats comparison
    print("\n--- Load Balance (rank_loads, last logged entry per layer, rank 0) ---")
    for mode in modes:
        _, planner, _ = results[mode]
        if not planner:
            continue
        print(f"\n  Mode: {mode}")
        for layer in sorted(planner.keys()):
            entries = planner[layer]
            rank0_entries = [e for e in entries if e["rank"] == 0]
            if rank0_entries:
                e = rank0_entries[-1]  # last entry
                loads = e["rank_loads"]
                print(f"    Layer {layer}: rank_loads={loads}  "
                      f"imbalance={e['imbalance']:.2f}  "
                      f"comm_vol={e['volume_proxy']:.0f}  "
                      f"load_proxy={e['load_proxy']:.3f}")

    # Communication volume comparison
    print("\n--- Communication Volume Proxy (rank 0, avg across layers) ---")
    for mode in modes:
        _, planner, _ = results[mode]
        if not planner:
            continue
        volumes = []
        for layer in planner:
            rank0 = [e for e in planner[layer] if e["rank"] == 0]
            if rank0:
                volumes.append(rank0[-1]["volume_proxy"])
        if volumes:
            print(f"  {mode:<23} avg_volume={avg(volumes):.0f}")

    # Key insight
    print("\n" + "=" * 100)
    print("KEY INSIGHT:")
    print("  load_only and comm_load should produce IDENTICAL rank_loads and volume_proxy")
    print("  because they use the same round-robin routing algorithm.")
    print("  comm_load_local_first should show LOWER volume_proxy because it")
    print("  assigns tokens to the local replica first, reducing all-to-all traffic.")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description="Analyze MoE profiling logs")
    parser.add_argument("output_dir", help="Directory containing profiling_<mode>.log files")
    args = parser.parse_args()

    results = {}
    for fname in sorted(os.listdir(args.output_dir)):
        if fname.startswith("profiling_") and fname.endswith(".log"):
            mode = fname[len("profiling_"):-len(".log")]
            filepath = os.path.join(args.output_dir, fname)
            phases, planner, iters = parse_log(filepath)
            results[mode] = (phases, planner, iters)
            print(f"Parsed {fname}: {sum(len(v) for v in phases.values())} phase entries, "
                  f"{sum(len(v) for v in planner.values())} planner entries, "
                  f"{len(iters)} iterations")

    if not results:
        print(f"No profiling log files found in {args.output_dir}")
        return

    print_comparison(results)


if __name__ == "__main__":
    main()
