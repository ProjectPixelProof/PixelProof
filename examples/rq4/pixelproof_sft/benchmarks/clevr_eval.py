#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on CLEVR (dpdl-benchmark/clevr),
a large purely-synthetic relational-VQA benchmark of rendered 3D shape
scenes: 15,000 labeled images x ~10 questions each in the `test` split
(~150k questions total) - vs. BLINK's IQ_Test subtask (150 examples), which
motivated adding this one alongside raven_eval.py.

Unlike RAVEN/BLINK/PuzzleVQA, CLEVR questions are open-vocabulary short
answers (a count, yes/no, or an object attribute) rather than a per-question
multiple-choice list. The full CLEVR answer vocabulary is a small fixed set
(28 words: yes/no, counts 0-10, 8 colors, 3 shapes, 2 sizes, 2 materials),
so that fixed set is shown as the candidate list for every question and
graded with the same extract_answer() helper used elsewhere in this suite.

This mirror stores every question/answer string as a stringified Python
bytes literal (e.g. "b'cylinder'") - `_unwrap_bytes_repr` strips that before
use. 15,000 images x ~10 questions is far more than needed for a transfer
check, so --images/--questions-per-image subsample down to a reasonable
size (defaults: 1,000 images x 1 question = 1,000 examples, still ~7x
BLINK's IQ_Test).
"""

import argparse
import json
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from grade import extract_answer  # noqa: E402

BYTES_REPR_RE = re.compile(r"^b'(.*)'$", re.DOTALL)

CANDIDATES = (
    ["yes", "no"] + [str(n) for n in range(11)]
    + ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
    + ["cube", "sphere", "cylinder"]
    + ["large", "small"]
    + ["rubber", "metal"]
)


def _unwrap_bytes_repr(text: str) -> str:
    m = BYTES_REPR_RE.match(text)
    return m.group(1) if m else text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--split", default="test",
                     help="both splits are fully labeled in this mirror (unlike upstream "
                          "CLEVR, whose official test split hides answers)")
    ap.add_argument("--images", type=int, default=1000, help="number of images to sample from")
    ap.add_argument("--questions-per-image", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5/3.8, which otherwise emits a chain-of-thought preamble that "
                          "blows past a terse max-new-tokens budget before any answer")
    ap.add_argument("--limit", type=int, default=None, help="cap on total examples, applied last")
    ap.add_argument("--type-filtered-options", action="store_true",
                     help="show only the options of the question's answer type (see options_for)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("dpdl-benchmark/clevr", split=args.split)
    if args.images:
        ds = ds.select(range(min(args.images, len(ds))))
    print(f"{len(ds)} CLEVR images, up to {args.questions_per_image} question(s) each")

    model, processor = load_model_and_processor(args.base, args.adapter)

    candidate_str = ", ".join(CANDIDATES)  # noqa: F841
    # --type-filtered-options: list only the answers of the question's own type (yes/no,
    # counts, colors, shapes, sizes or materials), instead of all 28 for every question.
    # The type is read from the gold answer (CLEVR has no question-type field in this
    # mirror); it reveals the answer's category, never the answer.
    TYPE_GROUPS = [CANDIDATES[0:2], CANDIDATES[2:13], CANDIDATES[13:21], CANDIDATES[21:24],
                   CANDIDATES[24:26], CANDIDATES[26:28]]
    def options_for(answer: str) -> list[str]:
        if not args.type_filtered_options:
            return CANDIDATES
        return next(g for g in TYPE_GROUPS if answer.lower() in g)
    records = []
    for img_idx, r in enumerate(ds):
        qa = r["question_answer"]
        n = min(args.questions_per_image, len(qa["question"]))
        for q_idx in range(n):
            question = _unwrap_bytes_repr(qa["question"][q_idx])
            answer = _unwrap_bytes_repr(qa["answer"][q_idx])
            records.append({
                "example_id": f"{img_idx}-{q_idx}",
                "image": r["image"].convert("RGB"),
                "prompt": (f"{question}\n"
                           f"Respond with ONLY one word or number from these options: "
                           f"{', '.join(options_for(answer))}. Do not explain."),
                "gt_answer": answer,
                "options": options_for(answer),
            })
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} total CLEVR examples after subsampling")

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens,
                               chat_template_kwargs):
        pred, method = extract_answer(raw, r["options"])
        correct = pred is not None and pred.lower() == r["gt_answer"].lower()
        graded.append({
            "example_id": r["example_id"], "gt_answer": r["gt_answer"],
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
    print(f"\n=== CLEVR: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
