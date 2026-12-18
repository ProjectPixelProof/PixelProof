#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on PGM (HuggingFaceM4/PGM),
DeepMind's Procedurally Generated Matrices - the same genre and schema as
RAVEN (raven_eval.py), but built from a richer, more systematic relation
vocabulary (shape/color/size/type crossed with constant/progression/XOR/OR/
AND/consistent_union) and far larger: 200,000 test examples in the "neutral"
regime used here, vs RAVEN's 2,000 per configuration.

Schema is identical to RAVEN's (panels/choices/target), so this reuses the
same compositing (8 context panels + 8 lettered choices into one image) and
letter-based grading as raven_eval.py. --limit defaults to 2,000 to keep
runtime comparable to the RAVEN run rather than working through all 200k.

A plain load_dataset(split="test") forces `datasets` to materialize every
split in the repo first, including the 1.2M-row train split, before it'll
serve a single test row - a one-time, unavoidable cost (~20-30 minutes) the
first time this runs on a given machine; results are cached locally after
that. streaming=True looks like the fix but isn't: this dataset's Image
feature has a batch-formatting path that throws
`ValueError: cannot reshape array of size 6 into shape (1,1,3)` once more
than one row is pulled through it, so plain (non-streaming) loading is used
here despite the slow first run.
"""

import argparse
import json
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

from raven_eval import LETTERS, compose  # noqa: E402

LETTER_RE = re.compile(r"\(?([A-H])\)?")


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
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceM4/PGM", split=args.split)
    # relation_structure_encoded/meta_target/meta_structure have a variable
    # number of relations (1-4) per example, which the declared fixed-shape
    # ndarray schema can't always match - dropping them here avoids a
    # ValueError from datasets' reshape path when iterating, since only
    # id/panels/choices/target are used below anyway.
    ds = ds.select_columns(["id", "panels", "choices", "target"])
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"{len(ds)} PGM examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = []
    for r in ds:
        letters = ", ".join(LETTERS[: len(r["choices"])])
        records.append({
            "id": r["id"],
            "image": compose(r["panels"], r["choices"]),
            "prompt": (
                "The top grid shows 8 panels of a 3x3 pattern-completion puzzle; "
                "the bottom-right panel (marked '?') is missing. Below the grid "
                "are 8 candidate panels labeled A-H. Pick the candidate that "
                "completes the pattern in the top grid according to the same "
                "rule(s) governing the other panels.\n"
                f"Respond with ONLY the letter of the correct option ({letters}). "
                "Do not explain."
            ),
            "gt_letter": LETTERS[r["target"]],
        })

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        m = LETTER_RE.search(raw.strip())
        pred = m.group(1) if m else None
        correct = pred is not None and pred == r["gt_letter"]
        graded.append({
            "id": r["id"], "gt_answer": r["gt_letter"], "model_raw_output": raw,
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
    print(f"\n=== PGM: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
