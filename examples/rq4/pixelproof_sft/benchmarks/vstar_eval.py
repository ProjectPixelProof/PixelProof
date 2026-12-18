#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on V* Bench (craigwu/vstar_bench,
`test` split, 191 examples, 2 categories: direct_attributes, relative_position).

From "V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs" (Wu &
Xie) - high-resolution real photos where the target detail needed to answer
is small relative to the whole image (a specific object's material/color, or
its position relative to another small object), designed to require actively
searching the image rather than relying on a single coarse global glance.
Distinct axis from every other real-world benchmark in this suite: those
mostly test general scene/document understanding, this specifically tests
fine-grained visual search/grounding on small targets in large images.

The `text` field already ships the fully-formatted prompt (question + lettered
choices + "answer with the option's letter" instruction), so it's used
as-is; grading is by letter against `label`, same convention as
blink_eval.py/raven_eval.py/pgm_eval.py (V*'s own `label` values are letters,
not content strings). Images are fetched from the dataset repo by the
relative path in the `image` field (e.g. "direct_attributes/sa_4690.jpg"),
not embedded - this dataset stores images as repo files, not an Image
feature column.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

LETTER_RE = re.compile(r"\(?([A-D])\)?")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--split", default="test")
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
    from huggingface_hub import hf_hub_download

    ds = load_dataset("craigwu/vstar_bench", split=args.split)
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} V* Bench examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for r in ds:
        img_path = hf_hub_download("craigwu/vstar_bench", r["image"], repo_type="dataset")
        records.append({
            "question_id": r["question_id"],
            "category": r["category"],
            "image": Image.open(img_path).convert("RGB"),
            "prompt": r["text"],
            "gt_letter": r["label"].strip().upper(),
        })

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        m = LETTER_RE.search(raw.strip())
        pred = m.group(1) if m else None
        correct = pred is not None and pred == r["gt_letter"]
        graded.append({
            "question_id": r["question_id"], "category": r["category"],
            "gt_answer": r["gt_letter"], "model_raw_output": raw,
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
    print(f"\n=== V* Bench: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    for cat in sorted(set(g["category"] for g in graded)):
        rows = [g for g in graded if g["category"] == cat]
        ca = sum(x["correct"] for x in rows) / len(rows)
        print(f"  {cat}: {ca:.1%}  ({sum(x['correct'] for x in rows)}/{len(rows)})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
