#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on RAVEN's Progressive Matrices
(HuggingFaceM4/RAVEN), a large purely-synthetic abstract-reasoning benchmark:
2,000 labeled test examples per figure configuration (center_single,
distribute_four, distribute_nine, left_center_single_right_center_single,
up_center_single_down_center_single, in_center_single_out_center_single,
in_distribute_four_out_center_single) - 14,000 total across all 7 - versus
BLINK's IQ_Test subtask (150 examples), which motivated adding this one.

Each row gives 8 context panels (an incomplete 3x3 matrix missing the
bottom-right cell) and 8 candidate answer panels; the task is to pick the
candidate that completes the pattern. Since this harness sends one image per
example, the 8 context panels + 8 choices are composited into a single grid
image with lettered choices (A-H), and grading is by letter like blink_eval.py.

Caveat: the original RAVEN dataset has a documented answer-set shortcut bias
(a model can sometimes guess the right panel from candidate statistics alone,
without using the context matrix). The de-biased variant is called I-RAVEN;
no native-format I-RAVEN mirror was found on the Hub, so this loads the
original RAVEN via HuggingFaceM4/RAVEN. Treat scores here as an upper bound
until spot-checked (e.g. rerun with the context panels blanked out) against
a context-blind baseline.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))

LETTER_RE = re.compile(r"\(?([A-H])\)?")
CONFIGS = [
    "center_single", "distribute_four", "distribute_nine",
    "left_center_single_right_center_single",
    "up_center_single_down_center_single",
    "in_center_single_out_center_single",
    "in_distribute_four_out_center_single",
]

PANEL = 160
PAD = 6
LETTERS = "ABCDEFGH"


def compose(panels: list[Image.Image], choices: list[Image.Image]) -> Image.Image:
    """3x3 context grid (blank '?' in the missing cell) stacked above a
    labeled row of len(choices) lettered choice panels.

    Bug fix (2026-09-11): the canvas used to be sized to grid_w alone
    (enough for the 3-column context grid), but the choices row below it
    needs room for all len(choices) panels side by side, which for RAVEN/PGM's
    8 choices is much wider than 3 columns. Choices beyond the 3rd were
    silently pasted outside the canvas and dropped by Pillow - the model was
    only ever shown choices A-C, never D-H, while the prompt and grading both
    still treated all 8 letters as visible options. canvas_w now takes
    whichever row (grid or choices) is wider, and the context grid is
    centered within it so it isn't stuck at the left edge of a much wider
    canvas.
    """
    grid_w = 3 * PANEL + 4 * PAD
    grid_h = 3 * PANEL + 4 * PAD
    choices_h = PANEL + 2 * PAD + 20
    choices_w = len(choices) * PANEL + (len(choices) + 1) * PAD
    canvas_w = max(grid_w, choices_w)
    grid_x_offset = (canvas_w - grid_w) // 2
    canvas = Image.new("RGB", (canvas_w, grid_h + choices_h), "white")
    draw = ImageDraw.Draw(canvas)

    for i, panel in enumerate(panels):
        row, col = divmod(i, 3)
        x = grid_x_offset + PAD + col * (PANEL + PAD)
        y = PAD + row * (PANEL + PAD)
        canvas.paste(panel.convert("RGB"), (x, y))
    qx = grid_x_offset + PAD + 2 * (PANEL + PAD)
    qy = PAD + 2 * (PANEL + PAD)
    draw.rectangle([qx, qy, qx + PANEL, qy + PANEL], outline="black", width=2)
    draw.text((qx + PANEL // 2 - 5, qy + PANEL // 2 - 8), "?", fill="black")

    y0 = grid_h
    x = PAD
    for letter, choice in zip(LETTERS, choices):
        canvas.paste(choice.convert("RGB"), (x, y0 + PAD))
        draw.text((x + PANEL // 2 - 4, y0 + PAD + PANEL + 2), letter, fill="black")
        x += PANEL + PAD
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--config", default="center_single", choices=CONFIGS)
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

    ds = load_dataset("HuggingFaceM4/RAVEN", args.config, split=args.split)
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} RAVEN/{args.config} examples")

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
    print(f"\n=== RAVEN/{args.config}: {label}")
    print(f"accuracy: {a:.1%}  ({sum(x['correct'] for x in graded)}/{len(graded)}, parse-fail {pf})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
