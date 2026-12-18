#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on VLMsAreBlind (all 7 tasks from
"Vision Language Models are Blind", arXiv 2407.06581), via the clean HF
dataset release XAI/vlmsareblind (8,016 examples, columns: task/image/prompt/
groundtruth/metadata).

Downstream-transfer check, same purpose as mathvista_eval.py: none of these
images/prompts overlap with the PixelProof training data, so this tests whether our
fine-tuning helps or hurts on a completely different visual-reasoning
distribution. Every VLMsAreBlind prompt already tells the model its expected
answer format (e.g. "in curly brackets e.g. {3}", "(row,column)", "Yes/No"),
so grading is a small set of format-aware extractors keyed off the HF `task`
label, grouped into 4 families: integer count, yes/no, single letter, and
row/col pair.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from grade import extract_answer  # noqa: E402  (reused for Yes/No)

INTEGER_TASKS = {
    "Line Plot Intersections", "Nested Squares",
    "Olympic Counting - Circles", "Olympic Counting - Pentagons",
    "Subway Connections",
}
YESNO_TASKS = {"Touching Circles"}
LETTER_TASKS = {"Circled Letter"}
PAIR_TASKS = {"Counting Grid - Word Grids", "Counting Grid - Blank Grids"}

# Forces generation to start from the answer's opening character instead of a
# free-form response - see generate_batch()'s docstring. Two of the INTEGER_
# TASKS (Subway Connections, Line Plot Intersections) reliably explain their
# reasoning in prose before answering with --disable-thinking alone (that flag
# only suppresses the <think> block, not prose in the regular response), which
# burns the max-new-tokens budget before any parseable answer appears; a
# tighter budget just truncates the explanation instead of preventing it. The
# other three INTEGER_TASKS and LETTER_TASKS already answer tersely on their
# own, so prefilling them too is a no-op, not a risk. PAIR_TASKS use the same
# mechanism with the "(" that opens their "(row,col)" format. YESNO_TASKS are
# left unprefilled (Yes/No has no natural leading character to force).
PREFILL_BY_TASK = {t: "{" for t in INTEGER_TASKS | LETTER_TASKS}
PREFILL_BY_TASK.update({t: "(" for t in PAIR_TASKS})


def prefill_for_prompt(task: str, prompt: str) -> str | None:
    """Prefill matching the format THIS prompt asks for. Each task has two
    prompt wordings, and they don't always request the same format: Olympic
    Counting's "Answer with only the number in numerical format" asks for no
    brackets (forcing "{" there produced junk / JSON point coordinates), and one
    Counting Grid wording asks for "rows={5} columns={6}" rather than "(5,6)"."""
    if task in PAIR_TASKS:
        if "rows={" in prompt:
            return "rows={"
        if "(row" in prompt or "(5,6)" in prompt:
            return "("
        return None
    if task in INTEGER_TASKS | LETTER_TASKS:
        return "{" if "curly bracket" in prompt else None
    return None

BRACE_INT_RE = re.compile(r"\{(-?\d+)\}")
ANY_INT_RE = re.compile(r"-?\d+")
BRACE_LETTER_RE = re.compile(r"\{([A-Za-z])\}")
PAREN_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
ROWS_COLS_RE = re.compile(r"rows\s*=?\s*\{?\s*(\d+)\s*\}?.*?columns?\s*=?\s*\{?\s*(\d+)\s*\}?",
                           re.IGNORECASE | re.DOTALL)


def grade_integer(raw: str, gt: str) -> tuple[str | None, bool]:
    m = BRACE_INT_RE.search(raw)
    if m:
        pred = m.group(1)
    else:
        matches = ANY_INT_RE.findall(raw)
        pred = matches[-1] if matches else None
    if pred is None:
        return None, False
    try:
        return pred, int(pred) == int(gt)
    except ValueError:
        return pred, False


def grade_yesno(raw: str, gt: str) -> tuple[str | None, bool]:
    pred, _ = extract_answer(raw, ["Yes", "No"])
    return pred, pred is not None and pred.lower() == gt.lower()


def grade_letter(raw: str, gt: str) -> tuple[str | None, bool]:
    m = BRACE_LETTER_RE.search(raw)
    if m:
        pred = m.group(1)
    else:
        alpha = [c for c in raw.strip() if c.isalpha()]
        pred = alpha[0] if alpha else None
    if pred is None:
        return None, False
    return pred, pred.lower() == gt.lower()


def grade_pair(raw: str, gt: str) -> tuple[str | None, bool]:
    gt_rows, gt_cols = (x.strip() for x in gt.split(","))
    m = PAREN_PAIR_RE.search(raw)
    if not m:
        m = ROWS_COLS_RE.search(raw)
    if m:
        pred_rows, pred_cols = m.group(1), m.group(2)
    else:
        nums = ANY_INT_RE.findall(raw)
        if len(nums) < 2:
            return None, False
        pred_rows, pred_cols = nums[0], nums[1]
    pred = f"{pred_rows},{pred_cols}"
    try:
        return pred, int(pred_rows) == int(gt_rows) and int(pred_cols) == int(gt_cols)
    except ValueError:
        return pred, False


def grade(task: str, raw: str, gt: str) -> tuple[str | None, bool, str]:
    if task in INTEGER_TASKS:
        pred, ok = grade_integer(raw, gt)
        return pred, ok, "integer"
    if task in YESNO_TASKS:
        pred, ok = grade_yesno(raw, gt)
        return pred, ok, "yesno"
    if task in LETTER_TASKS:
        pred, ok = grade_letter(raw, gt)
        return pred, ok, "letter"
    if task in PAIR_TASKS:
        pred, ok = grade_pair(raw, gt)
        return pred, ok, "pair"
    raise ValueError(f"unknown VLMsAreBlind task {task!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32,
                     help="all VLMsAreBlind prompts ask for a short formatted answer, "
                          "unlike MathVista's occasional need for computation")
    ap.add_argument("--disable-thinking", action="store_true",
                     help="pass enable_thinking=False to the chat template - needed for "
                          "Qwen3.5, which otherwise emits a chain-of-thought preamble that "
                          "blows past a terse max-new-tokens budget before any answer")
    ap.add_argument("--prefill-mode", choices=["prompt", "task"], default="prompt",
                     help="'prompt' (default): prefill the format each prompt wording asks for; "
                          "'task': older one-prefill-per-task behavior")
    ap.add_argument("--only-changed-prefill", action="store_true",
                     help="evaluate only items whose prefill differs between 'prompt' and 'task' "
                          "mode (to update results made in 'task' mode); output idx = original dataset index")
    ap.add_argument("--control", type=int, default=0,
                     help="with --only-changed-prefill: also run N random unchanged items as a "
                          "determinism check against earlier results")
    ap.add_argument("--no-prefill", action="store_true",
                     help="generate freely instead of forcing the answer's opening '{'/'(' - "
                          "pair with a large --max-new-tokens so reasoning isn't truncated")
    ap.add_argument("--per-task-limit", type=int, default=None,
                     help="cap examples per HF task label (stratified subsample); "
                          "omit to run the full 8,016-example set")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("XAI/vlmsareblind", split="valid")
    dataset_idx = list(range(len(ds)))

    def choose_prefill(task, prompt):
        if args.no_prefill:
            return None
        if args.prefill_mode == "task":
            return PREFILL_BY_TASK.get(task)
        return prefill_for_prompt(task, prompt)

    if args.only_changed_prefill:
        import random
        tasks, prompts = ds["task"], ds["prompt"]
        changed = [i for i in range(len(ds))
                   if prefill_for_prompt(tasks[i], prompts[i]) != PREFILL_BY_TASK.get(tasks[i])]
        unchanged = sorted(set(range(len(ds))) - set(changed))
        control = sorted(random.Random(args.seed).sample(unchanged, args.control)) if args.control else []
        dataset_idx = sorted(changed + control)
        ds = ds.select(dataset_idx)
        print(f"{len(changed)} items with a changed prefill + {len(control)} control items")
    if args.per_task_limit:
        import random
        rng = random.Random(args.seed)
        by_task = defaultdict(list)
        for i, t in enumerate(ds["task"]):
            by_task[t].append(i)
        keep = []
        for t, idxs in by_task.items():
            rng.shuffle(idxs)
            keep.extend(idxs[: args.per_task_limit])
        keep.sort()
        ds = ds.select(keep)
    print(f"{len(ds)} VLMsAreBlind examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = [{
        # with --only-changed-prefill idx is the original dataset index so the
        # rows can be spliced into full result files
        "idx": dataset_idx[i] if args.only_changed_prefill else i,
        "dataset_idx": dataset_idx[i],
        "task": r["task"],
        "image": r["image"].convert("RGB"),
        "prompt": r["prompt"],
        "groundtruth": r["groundtruth"],
        "prefill": choose_prefill(r["task"], r["prompt"]),
    } for i, r in enumerate(ds)]
    # run_batched batches contiguous records together, and a prefilled record
    # can't share a batch with a non-prefilled one (see generate_batch's
    # docstring). Sorting alone risks a boundary batch spilling across two
    # groups when a group's size isn't a multiple of --batch-size, so each
    # prefill group gets its own run_batched() call instead - final output
    # order doesn't matter, grading/summary below is keyed off "task", not idx.
    by_prefill = defaultdict(list)
    for r in records:
        by_prefill[r["prefill"] or ""].append(r)

    graded = []
    chat_template_kwargs = {"enable_thinking": False} if args.disable_thinking else None
    for prefill_group in by_prefill.values():
        for r, raw in run_batched(model, processor, prefill_group, args.batch_size,
                                   args.max_new_tokens, chat_template_kwargs):
            pred, correct, method = grade(r["task"], raw, r["groundtruth"])
            graded.append({
                "idx": r["idx"], "dataset_idx": r["dataset_idx"], "prefill": r["prefill"],
                "task": r["task"], "gt_answer": r["groundtruth"],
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
    print(f"\n=== VLMsAreBlind: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    by_task = defaultdict(list)
    for g in graded:
        by_task[g["task"]].append(g)
    print("by task:")
    for k in sorted(by_task):
        a, n, c, pf = acc(by_task[k])
        print(f"  {k:32s} {a:6.1%}  ({c:4d}/{n:4d})  parse-fail {pf}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
