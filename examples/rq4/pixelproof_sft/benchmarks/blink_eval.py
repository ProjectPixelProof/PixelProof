#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on BLINK's IQ_Test subtask
(BLINK-Benchmark/BLINK config "IQ_Test", 150 labeled examples in the `val`
split - `test` has hidden answers). Abstract visual pattern-completion
puzzles ("which picture continues the sequence") - purely synthetic,
same genre as PuzzleVQA/AlgoPuzzleVQA.

BLINK's own `choices` for this subtask are position labels ("Picture A",
"Picture B", ...) rather than meaningful content strings, so - unlike
puzzlevqa_eval.py/algopuzzlevqa_eval.py - grading is by letter (A/B/C/D),
not by matching choice text.

Only IQ_Test is supported here (the other 13 BLINK subtasks are real-photo
tasks, some requiring multiple images per question, which this harness -
built for one image per example - doesn't handle); --config exists for
completeness but will raise if a chosen subtask needs more than one image.
"""

import argparse
import json
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

LETTER_RE = re.compile(r"\(?([A-E])\)?")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--config", default="IQ_Test", help="BLINK subtask; only single-image ones work")
    ap.add_argument("--split", default="val", help="val has real labels; test's answers are hidden")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.8, which otherwise emits a chain-of-thought preamble that "
                          "blows past a terse max-new-tokens budget before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("BLINK-Benchmark/BLINK", args.config, split=args.split)
    if args.limit:
        ds = ds.select(range(args.limit))
    if any(r["image_2"] is not None for r in ds):
        raise SystemExit(f"BLINK subtask {args.config!r} needs >1 image per question; "
                          "this harness only supports single-image subtasks (e.g. IQ_Test).")
    print(f"{len(ds)} BLINK/{args.config} examples")

    n_choices = max(len(r["choices"]) for r in ds)
    letters = ", ".join("ABCDE"[i] for i in range(n_choices))

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = [{
        "idx": r["idx"],
        "image": r["image_1"].convert("RGB"),
        "prompt": f"{r['question']}\n"
                   + "\n".join(f"({c}) {t}" for c, t in zip("ABCDE", r["choices"]))
                   + f"\nRespond with ONLY the letter of the correct option ({letters}). Do not explain.",
        "gt_letter": LETTER_RE.search(r["answer"]).group(1),
    } for r in ds]

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        m = LETTER_RE.search(raw.strip())
        pred = m.group(1) if m else None
        correct = pred is not None and pred == r["gt_letter"]
        graded.append({
            "idx": r["idx"], "gt_answer": r["gt_letter"], "model_raw_output": raw,
            "parsed_answer": pred, "correct": correct,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    a = sum(x["correct"] for x in graded) / len(graded)
    pf = sum(x["parsed_answer"] is None for x in graded)
    label = f"checkpoint {args.adapter}" if args.adapter else f"base model {args.base}"
    print(f"\n=== BLINK/{args.config}: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
