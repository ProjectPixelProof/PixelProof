#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on DocVQA (lmms-lab/DocVQA,
"DocVQA" config, 5,349 validation examples: real scanned document pages -
forms, reports, tables - with free-form extractive questions).

This is a deliberately distant downstream-transfer probe compared to the rest
of this suite (BlindTest/MathVista/PuzzleVQA/AlgoPuzzleVQA/CLEVR/RAVEN/PGM/
BLINK): those are all synthetic renders in paper_mainline's own visual family
(abstract shapes, patterns, geometric diagrams). DocVQA needs reading real
embedded text off a real scanned page and extracting a short answer span -
a skill paper_mainline's SFT data never touches at all, so this is a good
place to look for "SFT doesn't transfer" rather than "SFT transfers less."

Each question ships multiple annotator-written acceptable answers (the
`answers` list) rather than a fixed multiple-choice set; extract_answer()
already handles a per-example candidate list (used the same way by
puzzlevqa_eval.py/algopuzzlevqa_eval.py for their 4-option lists), so it's
reused here with that per-example answers list as the candidates - not an
official ANLS score, but a reasonable normalized-match proxy consistent with
the rest of this suite's grading.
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
    ap.add_argument("--split", default="validation",
                     help="the official test split's answers are hidden (shared-task holdout)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble "
                          "before any answer")
    ap.add_argument("--limit", type=int, default=1500,
                     help="DocVQA's validation split is 5,349 examples; default caps it to "
                          "a still-large-enough subset to keep runtime reasonable")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split=args.split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"{len(ds)} DocVQA examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for r in ds:
        answers = list(dict.fromkeys(r["answers"]))  # de-dupe, keep order
        records.append({
            "question_id": r["questionId"],
            "image": r["image"].convert("RGB"),
            "prompt": (f"{r['question']}\n"
                       f"Respond with ONLY the short answer as it appears in the document, "
                       f"exactly as written. Do not explain."),
            "answers": answers,
        })

    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, method = extract_answer(raw, r["answers"])
        correct = pred is not None
        graded.append({
            "question_id": r["question_id"], "answers": r["answers"],
            "model_raw_output": raw, "parsed_answer": pred,
            "parse_method": method, "correct": correct,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    a = sum(x["correct"] for x in graded) / len(graded)
    pf = sum(x["parsed_answer"] is None for x in graded)
    label = f"checkpoint {args.adapter}" if args.adapter else f"base model {args.base}"
    print(f"\n=== DocVQA: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
