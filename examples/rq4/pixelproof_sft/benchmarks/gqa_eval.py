#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on GQA (lmms-lab/GQA,
testdev_balanced split, 12,578 examples): the standard large-scale
compositional visual-reasoning benchmark - real photos (from Visual Genome)
paired with questions programmatically generated from scene graphs, so most
questions chain multiple logical/spatial steps (e.g. "what color is the
object to the left of the chair that is behind the table?"). "balanced"
means the answer distribution is rebalanced so language-only priors can't
shortcut the questions - this is the standard eval split used for reporting
GQA numbers, not a train/test artifact of ours.

Every question/answer pair is run in full, no `types`/`structural` subsetting
- same reasoning as vlmsarebiased_eval.py's no-filtering stance: GQA's whole
point is compositional reasoning across question types (verify/query/choose/
compare/logical), and subsetting would undercut that.

Answers are short free-form words/phrases (e.g. "no", "left", "yellow"), one
gold answer per question - reuses extract_answer() from grade.py the same way
docvqa_eval.py does, with the single gt answer as the one-item candidate list.

The HF dataset splits images and instructions into separate configs; images
are embedded PIL images (not just Visual-Genome filenames/URLs like VSR), so
unlike vsr_eval.py this doesn't depend on a live per-example network fetch -
just an in-memory join by imageId, done once at load time.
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
    ap.add_argument("--max-new-tokens", type=int, default=16,
                     help="answers are short free-form words/phrases")
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble "
                          "before any answer")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    instructions = load_dataset("lmms-lab/GQA", "testdev_balanced_instructions",
                                 split="testdev")
    images_ds = load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev")
    image_by_id = {r["id"]: r["image"] for r in images_ds}
    print(f"{len(instructions)} GQA questions over {len(image_by_id)} images")

    if args.limit:
        instructions = instructions.select(range(min(args.limit, len(instructions))))

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = [{
        "id": r["id"],
        "question_type": r["types"]["structural"],
        "image": image_by_id[r["imageId"]].convert("RGB"),
        "prompt": (f"{r['question']}\n"
                   f"Answer with a single word or short phrase. Do not explain."),
        "gt_answer": r["answer"],
    } for r in instructions]

    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, method = extract_answer(raw, [r["gt_answer"]])
        correct = pred is not None and pred.lower() == r["gt_answer"].lower()
        graded.append({
            "id": r["id"], "question_type": r["question_type"], "gt_answer": r["gt_answer"],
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
    print(f"\n=== GQA: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    from collections import defaultdict
    by_type = defaultdict(list)
    for g in graded:
        by_type[g["question_type"]].append(g)
    print("by question type:")
    for k in sorted(by_type):
        a, n, c, pf = acc(by_type[k])
        print(f"  {k:12s} {a:6.1%}  ({c:5d}/{n:5d})  parse-fail {pf}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
