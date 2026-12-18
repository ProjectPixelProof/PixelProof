#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on "Vision Language Models are
Biased" (anvo25/vlms-are-biased, `main` split, 2,784 examples spanning 7
topics: Optical Illusion, Animals, Logos, Patterned Grid, Chess Pieces,
Flags, Game Boards). Every example is a real or minimally-edited image paired
with a question whose correct answer (`ground_truth`) differs from what a
model would answer purely from memorized prior knowledge (`expected_bias`) -
e.g. a dog image edited to have 5 legs (ground_truth=5, expected_bias=4, the
"normal" leg count), a chess board with an atypical piece count, a flag with
an altered star count, classic geometric optical illusions.

Distinct axis from every other benchmark in this suite: this doesn't test
raw difficulty, it tests whether the model actually looks at the image
instead of pattern-matching to what it "knows" the object should look like.
Every example is deliberately run in full (no topic subsetting) - the paper's
own point is that bias shows up unevenly across topics, so filtering to a
subset would undercut exactly what this benchmark is for.

Every prompt already specifies the required "{answer}" bracket format (e.g.
"Answer in curly brackets, e.g., {Yes} or {No}." or "... e.g., {9}."), so
generation is forced to start from a literal "{" via the same continue_final_
message prefill mechanism blindtest_eval.py uses for its bracket-format
tasks - see bench_common.generate_batch's docstring.
"""

import argparse
import json
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

BRACE_RE = re.compile(r"\{(.*?)\}")


def grade(raw: str, gt: str) -> tuple[str | None, bool]:
    m = BRACE_RE.search(raw)
    pred = m.group(1).strip() if m else None
    if pred is None:
        return None, False
    if pred.lower() == gt.lower():
        return pred, True
    try:
        return pred, int(pred) == int(gt)
    except ValueError:
        return pred, False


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

    # v1 of the dataset (before the November 2026 v2 update), as used for the paper's results
    ds = load_dataset("anvo25/vlms-are-biased", split="main",
                      revision="3761f9fd7163577534a7816c8bc1004035f2e2a0")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"{len(ds)} vlms-are-biased examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = [{
        "id": r["ID"],
        "topic": r["topic"],
        "sub_topic": r["sub_topic"],
        "image": r["image"].convert("RGB"),
        "prompt": r["prompt"],
        "gt_answer": r["ground_truth"],
        "expected_bias": r["expected_bias"],
        "prefill": "{",
    } for r in ds]

    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, correct = grade(raw, r["gt_answer"])
        matched_bias = pred is not None and pred.lower() == r["expected_bias"].lower()
        graded.append({
            "id": r["id"], "topic": r["topic"], "sub_topic": r["sub_topic"],
            "gt_answer": r["gt_answer"], "expected_bias": r["expected_bias"],
            "model_raw_output": raw, "parsed_answer": pred,
            "correct": correct, "matched_bias": matched_bias,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    a = sum(x["correct"] for x in graded) / len(graded)
    bias_rate = sum(x["matched_bias"] for x in graded) / len(graded)
    pf = sum(x["parsed_answer"] is None for x in graded)
    label = f"checkpoint {args.adapter}" if args.adapter else f"base model {args.base}"
    print(f"\n=== vlms-are-biased: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"answered with the biased prior instead of the image: {bias_rate:.1%}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
