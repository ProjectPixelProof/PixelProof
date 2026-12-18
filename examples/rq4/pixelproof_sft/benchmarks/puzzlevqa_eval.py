#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on PuzzleVQA (declare-lab/
PuzzleVQA, 2,000 examples, 20 categories x 100: synthetic abstract patterns
over color/shape/size/number - "what's the missing piece", 4-option
multiple choice).

Downstream-transfer check, same purpose as mathvista_eval.py/blindtest_
eval.py, but closer in genre to paper_mainline/BlindTest than MathVista:
synthetic renders (not real photos), precise single-word/number answers
from a fixed candidate set, no multi-step written reasoning required. Useful
as a same-domain-family control alongside MathVista's cross-domain result -
if fine-tuning transfers here too, that's evidence for "learned to perceive
synthetic diagrams better" rather than "just learned to answer tersely."

The dataset ships a single 'train' split (used here purely as an eval set,
matching how the PuzzleVQA paper itself evaluates on it) and stores
`options` as a stringified Python list, hence the literal_eval below.
"""

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from grade import extract_answer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32,
                     help="answers are a single word/number from a 4-option list")
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble that "
                          "blows past a terse max-new-tokens budget before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("declare-lab/PuzzleVQA", split="train")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} PuzzleVQA examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for i, r in enumerate(ds):
        options = [str(o) for o in ast.literal_eval(r["options"])]
        prompt = (f"{r['question']}\n"
                  f"Respond with ONLY one word from these options: {', '.join(options)}. "
                  f"Do not explain.")
        records.append({
            "idx": i,
            "category": r["category"],
            "image": r["image"].convert("RGB"),
            "prompt": prompt,
            "options": options,
            "gt_answer": r["answer"],
        })

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, method = extract_answer(raw, r["options"])
        correct = pred is not None and pred.lower() == r["gt_answer"].lower()
        graded.append({
            "idx": r["idx"], "category": r["category"], "gt_answer": r["gt_answer"],
            "options": r["options"], "model_raw_output": raw, "parsed_answer": pred,
            "parse_method": method, "correct": correct,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    def acc(items):
        c = sum(x["correct"] for x in items)
        pf = sum(x["parsed_answer"] is None for x in items)
        return c / len(items), len(items), c, pf

    a, n, c, pf = acc(graded)
    label = f"checkpoint {args.adapter}" if args.adapter else f"base model {args.base}"
    print(f"\n=== PuzzleVQA: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    by_cat = defaultdict(list)
    for g in graded:
        by_cat[g["category"]].append(g)
    print("by category:")
    for k in sorted(by_cat):
        a, n, c, pf = acc(by_cat[k])
        print(f"  {k:26s} {a:6.1%}  ({c:4d}/{n:4d})  parse-fail {pf}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
