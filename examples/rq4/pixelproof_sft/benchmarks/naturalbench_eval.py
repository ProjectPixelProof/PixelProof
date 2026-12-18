#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on NaturalBench (BaiqiL/
NaturalBench-lmms-eval, 7,600 examples, real photos): "natural adversarial"
VQA, selected specifically so a model that ignores the image can't beat
chance (built from paired image/question groups with alternating answers,
here already flattened to independent rows by the lmms-eval reformatting).
5,800 yes/no + 1,800 two-option multiple-choice (options embedded directly
in the question text, e.g. "Option: A:...; B:...;").

Downstream-transfer check, same purpose as the other bench scripts here -
a real-photo stress test specifically designed to punish shortcut/blind
answering, which is directly relevant to whether fine-tuning improved
actual visual grounding vs. just answer-formatting habits.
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

LETTER_RE = re.compile(r"\b([AB])\b")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble "
                          "before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("BaiqiL/NaturalBench-lmms-eval", split="test")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} NaturalBench examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for r in ds:
        if r["Question_Type"] == "yes_no":
            prompt = f"{r['Question']}\nRespond with ONLY one word: Yes or No. Do not explain."
        else:
            prompt = f"{r['Question']}\nRespond with ONLY the letter of the correct option (A or B). Do not explain."
        records.append({
            "idx": r["Index"], "qtype": r["Question_Type"],
            "image": r["Image"].convert("RGB"), "prompt": prompt, "gt_answer": r["Answer"],
        })

    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        if r["qtype"] == "yes_no":
            pred, method = extract_answer(raw, ["Yes", "No"])
        else:
            m = LETTER_RE.search(raw.strip())
            pred, method = (m.group(1), "letter") if m else (None, "no_match")
        correct = pred is not None and pred.lower() == r["gt_answer"].lower()
        graded.append({
            "idx": r["idx"], "qtype": r["qtype"], "gt_answer": r["gt_answer"],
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
    print(f"\n=== NaturalBench: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    by_qtype = defaultdict(list)
    for g in graded:
        by_qtype[g["qtype"]].append(g)
    print("by question type:")
    for k in sorted(by_qtype):
        a, n, c, pf = acc(by_qtype[k])
        print(f"  {k:16s} {a:6.1%}  ({c:5d}/{n:5d})  parse-fail {pf}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
