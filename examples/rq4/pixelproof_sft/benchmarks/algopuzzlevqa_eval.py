#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on AlgoPuzzleVQA (declare-lab/
AlgoPuzzleVQA, 1,800 examples, 18 puzzle types: synthetic algorithmic puzzles
- boolean logic, combinatorics, graph theory, optimization, search - each
with an exact programmatically-verifiable solution).

Downstream-transfer check, same purpose as puzzlevqa_eval.py and the closest
sibling to it (same lab, same synthetic-render + fixed-candidate-list
format), but a distinct puzzle domain (algorithmic reasoning over structured
objects rather than abstract color/shape patterns) - a second, independent
data point on "does the skill transfer within paper_mainline's own genre of
synthetic precise-answer puzzles."
"""

import argparse
import json
import sys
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
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble that "
                          "blows past a terse max-new-tokens budget before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("declare-lab/AlgoPuzzleVQA", split="data")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} AlgoPuzzleVQA examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for i, r in enumerate(ds):
        options = r["options"]
        prompt = (f"{r['question']}\n"
                  f"Respond with ONLY one word from these options: {', '.join(options)}. "
                  f"Do not explain.")
        records.append({
            "idx": i, "image": r["image"].convert("RGB"), "prompt": prompt,
            "options": options, "gt_answer": r["answer"],
        })

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, method = extract_answer(raw, r["options"])
        correct = pred is not None and pred.lower() == r["gt_answer"].lower()
        graded.append({
            "idx": r["idx"], "gt_answer": r["gt_answer"], "options": r["options"],
            "model_raw_output": raw, "parsed_answer": pred, "parse_method": method,
            "correct": correct,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    a = sum(x["correct"] for x in graded) / len(graded)
    pf = sum(x["parsed_answer"] is None for x in graded)
    label = f"checkpoint {args.adapter}" if args.adapter else f"base model {args.base}"
    print(f"\n=== AlgoPuzzleVQA: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
