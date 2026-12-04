#!/usr/bin/env python3
"""Inkling 2's text stack on real weights against ``record_oracle.py``'s output.

``stack`` runs `Inkling2TextModel` over a `DenseState`, outside the engine: it teacher-forces each oracle reply and
reports, per row, how many positions agree on the top token, the largest logit difference over the oracle's top-5 and,
where the top tokens differ, the oracle's top-1/top-2 gap (a near-tie flips under bf16). It then decodes greedily on
its own and reports where the reply first leaves the oracle's. Exits nonzero unless every disagreement is a near-tie
and, in fp32, the logits stay within a bound. In bf16 it judges tokens only; read its logit differences against
``noise_floor.py``'s.

``generate`` decodes greedily with no oracle, for Small: its reference does not fit beside it on one node.

    python test/inkling2/run_parity.py stack --ckpt <snapshot> --oracle out/oracle.json
    python test/inkling2/run_parity.py stack --ckpt <snapshot> --oracle out/oracle.json --pack-experts
    python test/inkling2/run_parity.py generate --ckpt <snapshot> --pack-experts --devices 4 --prompt "..."
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

NEAR_TIE = 0.25
# The largest logit difference a run may show over the oracle's top-5. fp32 on CPUs measured 2.1e-5 on Mini over
# prompts of 25 to 37 tokens, and the planted bug 3.6 to 5.2. bf16 takes no bound: on an H200 the reference is 2.9
# from itself (``noise_floor.py``), past where a bound tells the bug apart, because a rounding difference flips expert
# choices and the flips cascade. A long prompt does the same to fp32 (0.3 at 1778 tokens), so the fp32 bound is for
# short prompts; pass --max-logit-diff for anything else.
LOGIT_BOUND = {"float32": 1e-3, "bfloat16": None}


def build(ckpt: str, devices: list[str], pack_experts: bool, dtype: torch.dtype = torch.bfloat16):
    from mstar.model.inkling2.config import Inkling2Config
    from mstar.model.inkling2.language_model import Inkling2TextModel
    from mstar.model.inkling2.weight_loader import load_text_weights

    config = Inkling2Config.from_hf(ckpt)
    torch.set_default_dtype(dtype)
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
    load_text_weights(model, ckpt, dtype=dtype, pack_experts=pack_experts)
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
    config, model = build(args.ckpt, devices, args.pack_experts, getattr(torch, args.dtype))
    if args.plant_bug:
        # the check's own control: with one loop layer's MoE message gain zeroed, the run must report differences
        model.layers[config.loop_start].controllers.mlp.gain_weight.zero_()
        print("planted: the first loop layer's MoE message gain is zero", flush=True)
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
            "max_abs_logit_diff_top5": float(f"{worst:.3e}"), "flips": flips, "greedy_leaves_at": left,
            "prefill_s": round(prefill_s, 2), "decode_s_per_token": round(decode_s, 3),
        })
        print(json.dumps(report[-1]), flush=True)
    total, agreed = sum(r["reply_tokens"] for r in report), sum(r["top1_agree"] for r in report)
    worst = max(r["max_abs_logit_diff_top5"] for r in report)
    # Top-1 agreement alone passes a broken loop: with one layer's message gain zeroed, Mini still agrees on 95 of
    # 96 tokens while its logits move by 5. So the logits are held to a bound too, where one exists.
    bound = args.max_logit_diff if args.max_logit_diff is not None else LOGIT_BOUND[args.dtype]
    held = "no bound in bf16: tokens only" if bound is None else f"bound {bound}"
    print(f"top-1 agreement {agreed}/{total}; max |logit diff| over top-5 {worst} ({held}); "
          f"flips past a {NEAR_TIE} gap: {failed}")
    if args.out:
        json.dump({"ckpt": args.ckpt, "pack_experts": args.pack_experts, "rows": report}, open(args.out, "w"))
    return 1 if failed or (bound is not None and worst > bound) else 0


def generate(args) -> int:
    """Greedy replies with no oracle: for a checkpoint whose reference does not fit beside it (Small)."""
    from transformers import AutoTokenizer

    from mstar.model.inkling2.language_model import DenseState

    devices = [f"cuda:{i}" for i in range(args.devices)] if args.device == "cuda" else [args.device]
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, local_files_only=True)
    config, model = build(args.ckpt, devices, args.pack_experts, getattr(torch, args.dtype))
    rows = []
    for prompt in args.prompt:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt",
        )
        ids = (ids["input_ids"] if not isinstance(ids, torch.Tensor) else ids)[0]
        state, reply = DenseState(config), []
        start = time.time()
        logits = step(model, state, ids)
        prefill_s, start = time.time() - start, time.time()
        for _ in range(args.max_new_tokens):
            reply.append(int(logits.argmax()))
            if reply[-1] in config.stop_token_ids:
                break
            logits = step(model, state, torch.tensor([reply[-1]]))
        rows.append({
            "prompt": prompt, "prompt_tokens": len(ids), "reply_ids": reply, "text": tokenizer.decode(reply),
            "prefill_s": round(prefill_s, 2), "decode_s_per_token": round((time.time() - start) / len(reply), 3),
        })
        print(json.dumps(rows[-1]), flush=True)
    if args.out:
        json.dump({"ckpt": args.ckpt, "pack_experts": args.pack_experts, "rows": rows}, open(args.out, "w"))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("stack", "generate"):
        run = sub.add_parser(name)
        run.add_argument("--ckpt", required=True)
        run.add_argument("--out")
        run.add_argument("--device", default="cuda")
        run.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
        run.add_argument("--devices", type=int, default=1, help="GPUs to spread the layers over")
        run.add_argument("--pack-experts", action="store_true", help="keep NVFP4/MXFP8 experts packed on the device")
        if name == "stack":
            run.add_argument("--oracle", required=True)
            run.add_argument("--plant-bug", action="store_true", help="break one message gate: the run must fail")
            run.add_argument("--max-logit-diff", type=float, help="the logit bound, in place of the dtype's")
        else:
            run.add_argument("--prompt", action="append", required=True)
            run.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    sys.exit(stack(args) if args.command == "stack" else generate(args))


if __name__ == "__main__":
    main()
