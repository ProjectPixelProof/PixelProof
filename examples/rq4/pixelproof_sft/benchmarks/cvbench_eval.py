#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on CV-Bench (nyu-visionx/
CV-Bench, 2,638 examples, `test` split - real photos from ADE20K/COCO/
Omni3D): Cambrian-1's vision-centric benchmark, covering 2D object counting
+ spatial relationships and 3D depth ordering.

Downstream-transfer check, same purpose as the other bench scripts here -
the real-photo counterpart to our synthetic counting/spatial tasks
(paper_mainline's Olympic Counting, Nested Squares, etc. and BlindTest's
equivalents). Unlike blink_eval.py's IQ_Test subtask, CV-Bench's `choices`
are real content strings (e.g. actual counts, actual object names), so
grading matches choice TEXT via extract_answer rather than by letter -
consistent with how mathvista_eval.py/puzzlevqa_eval.py grade multi-choice.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from grade import extract_answer  # noqa: E402

LETTER_RE = re.compile(r"\(?([A-F])\)?")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble "
                          "before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("nyu-visionx/CV-Bench", split="test")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} CV-Bench examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for i, r in enumerate(ds):
        choices = r["choices"]
        letter = LETTER_RE.search(r["answer"]).group(1)
        gt_text = choices[ord(letter) - ord("A")]
        prompt = (f"{r['question']}\n"
                  f"Respond with ONLY one word from these options: {', '.join(choices)}. "
                  f"Do not explain.")
        records.append({
            "idx": r["idx"], "task": r["task"], "type": r["type"],
            "image": r["image"].convert("RGB"), "prompt": prompt,
            "choices": choices, "gt_answer": gt_text,
        })

    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, method = extract_answer(raw, r["choices"])
        correct = pred is not None and pred.lower() == r["gt_answer"].lower()
        graded.append({
            "idx": r["idx"], "task": r["task"], "type": r["type"], "gt_answer": r["gt_answer"],
            "model_raw_output": raw, "parsed_answer": pred, "parse_method": method,
            "correct": correct,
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
    print(f"\n=== CV-Bench: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    by_task = defaultdict(list)
    for g in graded:
        by_task[g["task"]].append(g)
    print("by task:")
    for k in sorted(by_task):
        a, n, c, pf = acc(by_task[k])
        print(f"  {k:24s} {a:6.1%}  ({c:4d}/{n:4d})  parse-fail {pf}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
