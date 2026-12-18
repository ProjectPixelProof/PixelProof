#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on A-OKVQA (HuggingFaceM4/
A-OKVQA, `validation` split, 1,145 examples - the official `test` split's
answers are hidden, same shared-task holdout situation as DocVQA's test
split, so validation is the standard split to eval against).

A-OKVQA ("Augmented" OK-VQA): real photos (COCO) with questions that
deliberately require outside/commonsense knowledge beyond what's visible in
the image, not just object recognition (e.g. "who married a person with a
sign like the one next to the chocolate sign?" - needs to recognize a visual
cue AND reason about world knowledge from it). Distinct axis from every
other benchmark in this suite: this probes whether SFT on paper_mainline's
synthetic diagram-reasoning data helps, hurts, or is neutral for real-world
knowledge-grounded reasoning, which is about as far from synthetic-diagram
territory as GQA/DocVQA/vlms-are-biased already are.

Uses the dataset's 4-way multiple-choice format (`choices` + `correct_choice_
idx`), graded by matching choice TEXT via extract_answer - same convention
as cvbench_eval.py/puzzlevqa_eval.py, not the free-form `direct_answers`
annotations (which exist per-example but aren't used here for grading
consistency with the rest of this suite).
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
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble "
                          "before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceM4/A-OKVQA", split="validation")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"{len(ds)} A-OKVQA examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for r in ds:
        choices = r["choices"]
        gt_text = choices[r["correct_choice_idx"]]
        prompt = (f"{r['question']}\n"
                  f"Respond with ONLY one word or phrase from these options: "
                  f"{', '.join(choices)}. Do not explain.")
        records.append({
            "question_id": r["question_id"],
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
            "question_id": r["question_id"], "gt_answer": r["gt_answer"],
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
    print(f"\n=== A-OKVQA: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
