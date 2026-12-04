#!/usr/bin/env python3
"""Inkling 2's text stack on real weights against ``record_oracle.py``'s output.

``stack`` runs `Inkling2TextModel` over a `DenseState`, outside the engine: it teacher-forces each oracle reply and
reports, per row, how many positions agree on the top token, the largest logit difference over the oracle's top-5 and,
where the top tokens differ, the oracle's top-1/top-2 gap (a near-tie flips under bf16). It then decodes greedily on
its own and reports where the reply first leaves the oracle's. Exits nonzero unless every disagreement is a near-tie.

    python test/inkling2/run_parity.py stack --ckpt <snapshot> --oracle out/oracle.json
    python test/inkling2/run_parity.py stack --ckpt <snapshot> --oracle out/oracle.json --pack-experts --devices 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

NEAR_TIE = 0.25


def build(ckpt: str, devices: list[str], pack_experts: bool):
    from mstar.model.inkling2.config import Inkling2Config
    from mstar.model.inkling2.language_model import Inkling2TextModel
    from mstar.model.inkling2.weight_loader import load_text_weights

    config = Inkling2Config.from_hf(ckpt)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(devices[0]):
            # the experts wait unallocated for the loader, so no second copy of them is ever resident
            model = Inkling2TextModel(config, allocate_experts=False)
    finally:
        torch.set_default_dtype(torch.float32)
    # contiguous runs of layers per device; the embeddings stay on the first, the head moves to the last
    per = -(-config.num_hidden_layers // len(devices))
    for i, layer in enumerate(model.layers):
        layer.to(devices[i // per])
    model.norm.to(devices[-1])
    model.unembed.to(devices[-1])
    start = time.time()
    load_text_weights(model, ckpt, dtype=torch.bfloat16, pack_experts=pack_experts)
    print(f"loaded {config.num_hidden_layers} layers ({config.num_visits} visits) in {time.time() - start:.0f}s",
          flush=True)
    for device in devices:
        if device.startswith("cuda"):
            print(f"  {device}: {torch.cuda.memory_allocated(device) / 2**30:.1f} GiB", flush=True)
    return config, model.eval().requires_grad_(False)


@torch.no_grad()
def step(model, state, ids: torch.Tensor) -> torch.Tensor:
    state.begin_step({0: len(ids)})
    hidden = model(model.embed_tokens(ids.to(model.embed.weight.device)), state)
    return model.logits(hidden[-1:])[0].float().cpu()


def stack(args) -> int:
    from mstar.model.inkling2.language_model import DenseState

    devices = [f"cuda:{i}" for i in range(args.devices)] if args.device == "cuda" else [args.device]
    config, model = build(args.ckpt, devices, args.pack_experts)
    oracle = json.load(open(args.oracle))
    failed, report = 0, []
    for row in oracle["rows"]:
        prompt, reply = torch.tensor(row["prompt_ids"]), row["reply_ids"]
        state = DenseState(config)
        start = time.time()
        logits = step(model, state, prompt)
        prefill_s = time.time() - start
        agree, worst, flips = 0, 0.0, []
        start = time.time()
        for i, token in enumerate(reply):
            top_ids, top_logits = torch.tensor(row["top_ids"][i]), torch.tensor(row["top_logits"][i])
            worst = max(worst, float((logits[top_ids] - top_logits).abs().max()))
            if int(logits.argmax()) == token:
                agree += 1
            else:
                gap = float(top_logits[0] - top_logits[1])
                flips.append((i, gap))
                failed += gap > NEAR_TIE
            if i + 1 < len(reply):
                logits = step(model, state, torch.tensor([token]))
        decode_s = (time.time() - start) / max(len(reply) - 1, 1)
        # free-running greedy: where it first leaves the oracle's reply
        state, own = DenseState(config), []
        logits = step(model, state, prompt)
        for _ in reply:
            own.append(int(logits.argmax()))
            if own[-1] != reply[len(own) - 1] or len(own) == len(reply):
                break
            logits = step(model, state, torch.tensor([own[-1]]))
        left = next((i for i, token in enumerate(own) if token != reply[i]), None)
        report.append({
            "prompt_tokens": len(prompt), "reply_tokens": len(reply), "top1_agree": agree,
            "max_abs_logit_diff_top5": round(worst, 4), "flips": flips, "greedy_leaves_at": left,
            "prefill_s": round(prefill_s, 2), "decode_s_per_token": round(decode_s, 3),
        })
        print(json.dumps(report[-1]), flush=True)
    total, agreed = sum(r["reply_tokens"] for r in report), sum(r["top1_agree"] for r in report)
    print(f"top-1 agreement {agreed}/{total}; max |logit diff| over top-5 "
          f"{max(r['max_abs_logit_diff_top5'] for r in report)}; flips past a {NEAR_TIE} gap: {failed}")
    if args.out:
        json.dump({"ckpt": args.ckpt, "pack_experts": args.pack_experts, "rows": report}, open(args.out, "w"))
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("stack")
    run.add_argument("--ckpt", required=True)
    run.add_argument("--oracle", required=True)
    run.add_argument("--out")
    run.add_argument("--device", default="cuda")
    run.add_argument("--devices", type=int, default=1, help="GPUs to spread the layers over")
    run.add_argument("--pack-experts", action="store_true", help="keep NVFP4/MXFP8 experts packed on the device")
    args = parser.parse_args()
    sys.exit(stack(args))


if __name__ == "__main__":
    main()
