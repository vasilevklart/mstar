#!/usr/bin/env python3
"""How far bf16 moves Inkling 2's logits between two runs of the *same* weights, to read ``run_parity.py``'s numbers
against.

A looped MoE in bf16 is not smooth: a rounding difference can change which experts a token routes to at any of its 48
layer visits. So the reference disagrees with itself when it computes the same positions two ways, through its cache
token by token and in one uncached forward. That gap is the floor; the stack's gap to the reference means something
only against it.

For each oracle row this teacher-forces the reply four ways (the reference cached and uncached, the stack step by
step and in one prefill) and reports, for each pair, the largest and the mean logit difference over the oracle's
top-5, and how many positions agree on the top token.

    PYTHONPATH=<pydeps with Transformers >= 5.24>:. python test/inkling2/noise_floor.py \
        --ckpt <snapshot> --oracle out/oracle.json --out out/noise_floor.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--out")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--rows", type=int, nargs="*", help="oracle rows to run, by index; all by default")
    args = parser.parse_args()
    from run_parity import build
    from transformers import AutoModelForMultimodalLM

    from mstar.model.inkling2.language_model import DenseState

    dtype = getattr(torch, args.dtype)
    reference = AutoModelForMultimodalLM.from_pretrained(
        args.ckpt, dtype=dtype, device_map=args.device, local_files_only=True, use_kernels=False,
    ).eval()
    # packed experts decode to the same weights, and leave room for the reference beside them
    config, model = build(args.ckpt, [args.device], True, dtype)
    embed_device = model.embed.weight.device

    def stack(steps: list[torch.Tensor], keep: int) -> torch.Tensor:
        state, out = DenseState(config), []
        for ids in steps:
            state.begin_step({0: len(ids)})
            hidden = model(model.embed_tokens(ids.to(embed_device)), state)
            # only the last positions are compared, and a long prompt's logits are gigabytes
            out.append(model.logits(hidden[-keep:]).float().cpu())
        return torch.cat(out)[-keep:]

    pairs, totals = {}, {}
    rows = json.load(open(args.oracle))["rows"]
    for row in rows if not args.rows else [rows[i] for i in args.rows]:
        prompt, reply = torch.tensor(row["prompt_ids"]), torch.tensor(row["reply_ids"])
        forced = torch.cat([prompt, reply[:-1]])
        keep, top = len(reply), torch.tensor(row["top_ids"])
        out = reference(input_ids=prompt[None].to(args.device), use_cache=True)
        cached = [out.logits[0, -1:]]
        for token in reply[:-1]:
            out = reference(input_ids=token.view(1, 1).to(args.device), cache=out.cache, use_cache=True)
            cached.append(out.logits[0, -1:])
        runs = {
            "reference cached": torch.cat(cached).float().cpu(),
            "reference uncached": reference(input_ids=forced[None].to(args.device)).logits[0, -keep:].float().cpu(),
            "stack stepwise": stack([prompt, *reply[:-1].view(-1, 1)], keep),
            "stack one prefill": stack([forced], keep),
        }
        for a, b in itertools.combinations(runs, 2):
            diff = (runs[a].gather(1, top) - runs[b].gather(1, top)).abs()
            agree = int((runs[a].argmax(-1) == runs[b].argmax(-1)).sum())
            worst, total, count, agreed = totals.get((a, b), (0.0, 0.0, 0, 0))
            totals[a, b] = (max(worst, float(diff.max())), total + float(diff.sum()), count + diff.numel(),
                            agreed + agree)
            # where in the reply the pair is furthest apart, and how many positions pass 1.0: one outlier or a drift
            per_position = diff.amax(dim=1)
            print(f"  [{len(prompt)} prompt tokens] {a} vs {b}: max {float(per_position.max()):.3e} at reply "
                  f"position {int(per_position.argmax())}, {int((per_position > 1.0).sum())}/{keep} past 1.0",
                  flush=True)
    positions = None
    for (a, b), (worst, total, count, agreed) in totals.items():
        positions = count // 5
        pairs[f"{a} vs {b}"] = {"max": float(f"{worst:.3e}"), "mean": float(f"{total / count:.3e}"),
                                "top1_agree": agreed, "positions": positions}
        print(f"{a:>19} vs {b:<19} max {worst:8.3e}  mean {total / count:8.3e}  top-1 {agreed}/{positions}",
              flush=True)
    if args.out:
        json.dump({"ckpt": args.ckpt, "dtype": args.dtype, "pairs": pairs}, open(args.out, "w"))


if __name__ == "__main__":
    main()
