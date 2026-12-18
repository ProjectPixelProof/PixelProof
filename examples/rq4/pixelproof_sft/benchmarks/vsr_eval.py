#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on Visual Spatial Reasoning
(cambridgeltl/vsr_zeroshot or vsr_random, official HF mirror of "Visual
Spatial Reasoning", Liu et al. 2023): a caption states a spatial relation
between two objects in a real photo (e.g. "The car is behind the
suitcase."); the model judges it True or False.

Downstream-transfer check, same purpose as mathvista_eval.py/blindtest_
eval.py/puzzlevqa_eval.py, but the deliberate opposite control to
puzzlevqa_eval.py: real COCO photos (not synthetic renders), binary
judgment (not multi-choice), single spatial relation per question (not a
compound puzzle). Useful for separating "does fine-tuning hurt spatial
reasoning in general" from "does it specifically hurt on real photos" -
compare against MathVista's natural-image subset and PuzzleVQA's synthetic
result.

--config selects the VSR paper's two train/test split protocols: "random"
(iid) or "zeroshot" (test concept combinations never seen in train, a
harder generalization probe). Neither overlaps with the PixelProof training data.

Unlike MathVista/VLMsAreBlind/PuzzleVQA, this HF dataset does NOT embed images -
`image` is just a COCO filename; the actual pixels have to be fetched from
`image_link` (images.cocodataset.org) at eval time. That's a real reliability
tradeoff versus the other benchmarks here: this one depends on a live network
fetch per example, not just a HF Hub download once at the start.
"""

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--config", choices=["random", "zeroshot"], default="zeroshot")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=8,
                     help="answer is a single word, True or False")
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble "
                          "before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset(f"cambridgeltl/vsr_{args.config}", split=args.split)
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} VSR ({args.config}/{args.split}) examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    skipped = 0
    for i, r in enumerate(ds):
        try:
            resp = requests.get(r["image_link"], timeout=10)
            resp.raise_for_status()
            image = Image.open(io.BytesIO(resp.content)).convert("RGB")
        except Exception as e:
            skipped += 1
            print(f"  skip idx={i} ({r['image_link']}): {e}")
            continue
        records.append({
            "idx": i,
            "relation": r["relation"],
            "image": image,
            "prompt": f"True or False: {r['caption']}\n"
                       "Respond with ONLY one word: True or False. Do not explain.",
            "gt_answer": "True" if r["label"] == 1 else "False",
        })
    if skipped:
        print(f"{skipped} examples skipped (image fetch failed)")

    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        stripped = raw.strip().lower()
        if stripped.startswith("true"):
            pred = "True"
        elif stripped.startswith("false"):
            pred = "False"
        else:
            pred = None
        correct = pred is not None and pred == r["gt_answer"]
        graded.append({
            "idx": r["idx"], "relation": r["relation"], "gt_answer": r["gt_answer"],
            "model_raw_output": raw, "parsed_answer": pred, "correct": correct,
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
    print(f"\n=== VSR ({args.config}): {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    by_rel = defaultdict(list)
    for g in graded:
        by_rel[g["relation"]].append(g)
    print("by relation (top 15 by n):")
    for k, items in sorted(by_rel.items(), key=lambda kv: -len(kv[1]))[:15]:
        a, n, c, pf = acc(items)
        print(f"  {k:20s} {a:6.1%}  ({c:4d}/{n:4d})  parse-fail {pf}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
