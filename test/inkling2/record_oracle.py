#!/usr/bin/env python3
"""Greedy replies of an Inkling 2 checkpoint through Transformers' reference, for ``run_parity.py`` to judge against.

The oracle never imports mstar. It needs Transformers 5.24 or later, which first ships ``inkling2_loop``; put one on
``PYTHONPATH`` where the serving venv's is older. For each prompt it records the ids its chat template renders, the
greedy reply, and at every reply position the top-5 ids and logits.

    python test/inkling2/record_oracle.py --ckpt <snapshot> --out out/oracle.json --max-new-tokens 48
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import torch

TOP_K = 5
PROMPTS = (
    "What is the capital of Portugal? Answer in one word.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in two sentences why the sky is blue.",
    "List the first eight prime numbers, separated by commas.",
    "Translate to French: The weather is nice today and we will walk to the river.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the trip?",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    parser.add_argument("--prompts", type=int, default=len(PROMPTS), help="how many of the prompts to run")
    parser.add_argument("--long-prompt-tokens", type=int, default=0, help="add one prompt padded past this length")
    args = parser.parse_args()
    assert "mstar" not in sys.modules, "the oracle owes nothing to the code it judges"
    import transformers
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt, local_files_only=True)
    start = time.time()
    # use_kernels defaults to on and then needs the `kernels` package and Hub kernels; the oracle is the plain
    # PyTorch path, which downloads nothing
    model = AutoModelForMultimodalLM.from_pretrained(
        args.ckpt, dtype=getattr(torch, args.dtype), device_map=args.device, local_files_only=True,
        use_kernels=False,
    ).eval()
    print(f"loaded {type(model).__name__} in {time.time() - start:.0f}s", flush=True)
    prompts = list(PROMPTS[:args.prompts])
    if args.long_prompt_tokens:
        filler = " ".join(f"Item {i} is {i * 7 % 13}." for i in range(args.long_prompt_tokens // 6))
        prompts.append(f"{filler}\nWhat is item 3? Answer with the number only.")
    rows = []
    for prompt in prompts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt",
        )
        ids = (ids["input_ids"] if not isinstance(ids, torch.Tensor) else ids).to(args.device)
        reply, top_ids, top_logits = [], [], []
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=True)
            for _ in range(args.max_new_tokens):
                logits = out.logits[0, -1].float()
                top = logits.topk(TOP_K)
                reply.append(int(top.indices[0]))
                top_ids.append(top.indices.tolist())
                top_logits.append(top.values.tolist())
                if reply[-1] == model.config.eos_token_id:
                    break
                out = model(input_ids=top.indices[:1][None], cache=out.cache, use_cache=True)
        rows.append({
            "prompt": prompt, "prompt_ids": ids[0].tolist(), "reply_ids": reply, "top_ids": top_ids,
            "top_logits": top_logits, "text": tokenizer.decode(reply),
        })
        print(f"[{len(ids[0])} prompt tokens] {rows[-1]['text']!r}", flush=True)
    with open(args.out, "w") as f:
        json.dump({
            "transformers": transformers.__version__, "ckpt": args.ckpt, "dtype": args.dtype, "device": args.device,
            "rows": rows,
        }, f)


if __name__ == "__main__":
    main()
