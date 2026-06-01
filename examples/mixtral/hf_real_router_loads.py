#!/usr/bin/env python3
"""Measure real Mixtral router expert-load imbalance on real text.

This uses HuggingFace Transformers and the real Mixtral checkpoint directly.
It does not train and does not use Megatron checkpoint conversion.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def imbalance_max_over_mean(loads: torch.Tensor) -> float:
    loads = loads.float()
    mean = loads.mean().item()
    return float(loads.max().item() / mean) if mean > 0 else 0.0


def coeff_var(loads: torch.Tensor) -> float:
    loads = loads.float()
    mean = loads.mean().item()
    return float(loads.std(unbiased=False).item() / mean) if mean > 0 else 0.0


def read_texts(path: Path, limit: int) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            texts.append(text)
            if len(texts) >= limit:
                break
    return texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/mnt/sdb1/ltt/ltt/moe/model/Mixtral-8x7B")
    parser.add_argument("--text", default="/mnt/sdb1/ltt/ltt/ant/data/wiki-data/wiki_text_100k.txt")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--rank-groups", type=int, default=2)
    parser.add_argument("--print-steps", action="store_true", help="Print per-micro-batch per-layer loads")
    parser.add_argument("--csv", default="", help="Optional CSV path for per-micro-batch per-layer stats")
    args = parser.parse_args()

    model_path = Path(args.model)
    text_path = Path(args.text)
    texts = read_texts(text_path, args.samples)
    if not texts:
        raise RuntimeError(f"no texts read from {text_path}")

    print(f"Loading tokenizer from {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model from {model_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        output_router_logits=True,
    )
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    num_experts = int(model.config.num_local_experts)
    top_k = int(model.config.num_experts_per_tok)
    total_expert_loads = torch.zeros(num_layers, num_experts, dtype=torch.long)
    per_layer_imbalances: list[list[float]] = [[] for _ in range(num_layers)]
    per_layer_cvs: list[list[float]] = [[] for _ in range(num_layers)]
    per_layer_min_loads: list[list[float]] = [[] for _ in range(num_layers)]
    per_layer_mean_loads: list[list[float]] = [[] for _ in range(num_layers)]
    per_layer_max_loads: list[list[float]] = [[] for _ in range(num_layers)]
    csv_rows: list[dict[str, str]] = []

    print(
        f"Running {len(texts)} samples, batch_size={args.batch_size}, "
        f"max_length={args.max_length}, layers={num_layers}, experts={num_experts}, top_k={top_k}",
        flush=True,
    )

    with torch.inference_mode():
        for start in range(0, len(texts), args.batch_size):
            batch_texts = texts[start : start + args.batch_size]
            batch = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch, output_router_logits=True, use_cache=False)
            router_logits = outputs.router_logits
            step = start // args.batch_size
            for layer_idx, logits in enumerate(router_logits):
                # logits: [tokens, num_experts] in current Transformers Mixtral.
                topk = torch.topk(logits.float(), k=top_k, dim=-1).indices.reshape(-1).cpu()
                loads = torch.bincount(topk, minlength=num_experts)[:num_experts]
                total_expert_loads[layer_idx] += loads
                imb = imbalance_max_over_mean(loads)
                cv = coeff_var(loads)
                min_load = float(loads.min().item())
                mean_load = float(loads.float().mean().item())
                max_load = float(loads.max().item())
                per_layer_imbalances[layer_idx].append(imb)
                per_layer_cvs[layer_idx].append(cv)
                per_layer_min_loads[layer_idx].append(min_load)
                per_layer_mean_loads[layer_idx].append(mean_load)
                per_layer_max_loads[layer_idx].append(max_load)

                rank_loads = []
                if args.rank_groups > 0:
                    per_rank = (num_experts + args.rank_groups - 1) // args.rank_groups
                    for rank in range(args.rank_groups):
                        s = rank * per_rank
                        e = min((rank + 1) * per_rank, num_experts)
                        rank_loads.append(int(loads[s:e].sum().item()))

                if args.print_steps:
                    print(
                        f"[Step Load] step={step} layer={layer_idx + 1} "
                        f"expert_imbalance={imb:.2f} cv={cv:.2f} "
                        f"expert_loads={loads.tolist()} rank_loads={rank_loads}",
                        flush=True,
                    )

                if args.csv:
                    csv_rows.append(
                        {
                            "step": str(step),
                            "layer": str(layer_idx + 1),
                            "expert_imbalance": f"{imb:.6f}",
                            "cv": f"{cv:.6f}",
                            "min_expert_load": f"{min_load:.0f}",
                            "mean_expert_load": f"{mean_load:.6f}",
                            "max_expert_load": f"{max_load:.0f}",
                            "expert_loads": " ".join(str(x) for x in loads.tolist()),
                            "rank_loads": " ".join(str(x) for x in rank_loads),
                        }
                    )
            if (start + len(batch_texts)) % 8 == 0:
                print(f"processed {start + len(batch_texts)}/{len(texts)}", flush=True)

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "step",
                    "layer",
                    "expert_imbalance",
                    "cv",
                    "min_expert_load",
                    "mean_expert_load",
                    "max_expert_load",
                    "expert_loads",
                    "rank_loads",
                ],
            )
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"saved per-step stats to {csv_path}", flush=True)

    print("\nPer-layer expert token load summary over micro-batches")
    print("Layer | min_tokens | mean_tokens | max_tokens")
    print("-" * 52)
    for layer_idx in range(num_layers):
        min_loads = torch.tensor(per_layer_min_loads[layer_idx], dtype=torch.float)
        mean_loads = torch.tensor(per_layer_mean_loads[layer_idx], dtype=torch.float)
        max_loads = torch.tensor(per_layer_max_loads[layer_idx], dtype=torch.float)
        print(
            f"{layer_idx + 1:5d} | "
            f"{min_loads.min().item():10.0f} | "
            f"{mean_loads.mean().item():11.2f} | "
            f"{max_loads.max().item():10.0f}",
            flush=True,
        )

    print("\nAggregated across all processed samples")
    print("Layer | ExpertImb(max/mean) | CV | Expert loads | Rank loads")
    print("-" * 100)
    for layer_idx in range(num_layers):
        loads = total_expert_loads[layer_idx]
        rank_loads = []
        if args.rank_groups > 0:
            per_rank = (num_experts + args.rank_groups - 1) // args.rank_groups
            for rank in range(args.rank_groups):
                s = rank * per_rank
                e = min((rank + 1) * per_rank, num_experts)
                rank_loads.append(int(loads[s:e].sum().item()))
        print(
            f"{layer_idx + 1:5d} | "
            f"{imbalance_max_over_mean(loads):19.2f} | "
            f"{coeff_var(loads):.2f} | "
            f"{loads.tolist()} | "
            f"{rank_loads}",
            flush=True,
        )


if __name__ == "__main__":
    main()
