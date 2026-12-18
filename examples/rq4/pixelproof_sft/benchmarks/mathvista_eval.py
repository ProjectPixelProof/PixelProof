#!/usr/bin/env python
"""Evaluate a base or LoRA-adapted checkpoint on MathVista testmini (public,
answer-bearing split, 1000 examples: AI4Math/MathVista on HuggingFace).

Downstream-transfer check: this benchmark has nothing to do with the PixelProof training data
and was never seen in training, so it tests whether fine-tuning on our narrow
task helped or hurt general visual-math reasoning. Uses MathVista's own
pre-formatted `query` field as the prompt (matches the published eval
protocol) and a MathVista-specific grader (multi_choice reads the final option
letter the prompt asks for - see grade_multi_choice; free_form does type-aware
int/float/text comparison).
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR))
from grade import extract_answer  # noqa: E402  (reused for multi_choice only)

INT_RE = re.compile(r"-?\d+")
FLOAT_RE = re.compile(r"-?\d+\.?\d*")

LETTERS = "ABCDEFGH"
# Letter only in answer position; the letter itself is case-sensitive so the
# article "a" in "the answer is a triangle" never reads as option A.
EXPLICIT_LETTER_RE = re.compile(
    r"(?i:option|answer|choice)\s*(?i:is)?\s*:?\s*\**\(?([A-H])\)?\**(?![A-Za-z])")
FINAL_LINE_LETTER_RE = re.compile(
    r"^[\W_]*([A-H])[\W_]*$"              # "B", "(B)", "**B**", "B."
    r"|^[\s*_]*\(([A-H])\)"               # "(A) yes"
    r"|^\**([A-H])\**[.:)]\s")            # "A. yes", "A) yes"
# Final answers the letter regexes above miss: LaTeX "\boxed{B}" / "\boxed{(B) 145°}",
# and Chinese "正确答案是 (C)" / "选 (A)" (Qwen sometimes answers MathVista in Chinese).
BOXED_LETTER_RE = re.compile(r"\\boxed\{\s*\(?([A-H])\)?(?![A-Za-z])")
ZH_LETTER_RE = re.compile(r"(?:答案|选项|选)[^A-H\n]{0,8}\(?([A-H])\)?(?![A-Za-z])")


def normalize_text(s: str) -> str:
    return re.sub(r"[\s\.\,\!\:\;\"\'\*\)\(]+$", "", s.strip().lower()).strip()


def grade_free_form(raw: str, answer: str, answer_type: str, precision) -> tuple[str | None, bool]:
    """Returns (parsed_prediction_as_str, correct)."""
    stripped = raw.strip()
    if answer_type == "integer":
        matches = INT_RE.findall(stripped)
        if not matches:
            return None, False
        pred = matches[-1]
        try:
            return pred, int(pred) == int(float(answer))
        except ValueError:
            return pred, False
    if answer_type == "float":
        matches = FLOAT_RE.findall(stripped)
        matches = [m for m in matches if m not in ("", "-", ".")]
        if not matches:
            return None, False
        pred = matches[-1]
        try:
            p = round(float(pred), int(precision) if precision else 2)
            a = round(float(answer), int(precision) if precision else 2)
            return pred, abs(p - a) < 1e-6
        except ValueError:
            return pred, False
    if answer_type == "list":
        # rare (2/1000 examples): loose best-effort token-set comparison
        pred_tokens = {normalize_text(t) for t in re.split(r"[,\s]+", stripped) if t}
        ans_tokens = {normalize_text(t) for t in re.split(r"[,\s]+", answer) if t}
        return stripped, pred_tokens == ans_tokens
    # text
    first_line = stripped.splitlines()[0] if stripped else ""
    norm = normalize_text(first_line)
    ans_norm = normalize_text(answer)
    if norm == ans_norm:
        return norm, True
    # fall back to substring containment either direction (short numeric/word answers)
    return norm, bool(ans_norm) and (ans_norm in norm or norm in ans_norm)


def grade_multi_choice(raw: str, choices: list[str], answer: str) -> tuple[str | None, str, bool]:
    """Returns (parsed_choice, method, correct).

    MathVista's query lists the choices as (A)/(B)/... and asks for the option
    letter, so the model's final letter is its answer. Matching option *text*
    anywhere in the output (extract_answer) credits whichever option is
    mentioned first, often mid-reasoning, and ignores the letter entirely.
    Without a letter, option text is only accepted from the final line.
    """
    text = raw.strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]  # noqa: E741
    letter = None
    if lines:
        m = FINAL_LINE_LETTER_RE.match(lines[-1])
        if m:
            letter = next(g for g in m.groups() if g)
    if letter is None:
        hits = [m.group(1) for m in EXPLICIT_LETTER_RE.finditer(text[-300:])]
        letter = hits[-1] if hits else None
    if letter is None:
        hits = [m.group(1) for m in BOXED_LETTER_RE.finditer(text[-300:])] or \
               [m.group(1) for m in ZH_LETTER_RE.finditer(text[-300:])]
        letter = hits[-1] if hits else None
    if letter is not None and LETTERS.index(letter) < len(choices):
        pred = choices[LETTERS.index(letter)]
        return pred, "final_letter", pred.strip().lower() == answer.strip().lower()
    pred, method = extract_answer(lines[-1] if lines else "", choices)
    if method not in ("exact", "last_word"):
        # an option merely mentioned in the last line (often truncated
        # reasoning) is not an answer
        return None, "no_answer", False
    return pred, f"final_line_{method}", pred.lower() == answer.lower()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", default=None,
                     help="path to checkpoint dir; omit to evaluate the pure base model")
    ap.add_argument("--base", default="google/gemma-4-12B-it")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=768,
                     help="MathVista questions often need multi-step chain-of-thought "
                          "before the final answer, unlike PixelProof's terse "
                          "single-token answers; a smoke test at 256 truncated mid-reasoning "
                          "and measured 33%% accuracy on 6 examples vs 50%% at 768")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from bench_common import load_model_and_processor, run_batched
    from datasets import load_dataset

    ds = load_dataset("AI4Math/MathVista", split="testmini")
    if args.limit:
        ds = ds.select(range(args.limit))
    print(f"{len(ds)} MathVista testmini examples")

    model, processor = load_model_and_processor(args.base, args.adapter)

    records = [{
        "pid": r["pid"],
        "image": r["decoded_image"].convert("RGB"),
        "prompt": r["query"],
        "question_type": r["question_type"],
        "answer_type": r["answer_type"],
        "answer": r["answer"],
        "choices": r["choices"],
        "precision": r["precision"],
        "metadata": r["metadata"],
    } for r in ds]

    graded = []
    for r, raw in run_batched(model, processor, records, args.batch_size, args.max_new_tokens):
        if r["question_type"] == "multi_choice":
            pred, method, correct = grade_multi_choice(raw, r["choices"], r["answer"])
        else:
            pred, correct = grade_free_form(raw, r["answer"], r["answer_type"], r["precision"])
            method = "type_aware"
        graded.append({
            "pid": r["pid"], "question_type": r["question_type"],
            "answer_type": r["answer_type"], "gt_answer": r["answer"],
            "model_raw_output": raw, "parsed_answer": pred, "parse_method": method,
            "correct": correct, "category": r["metadata"].get("category"),
            "skills": r["metadata"].get("skills"),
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
    print(f"\n=== MathVista testmini: {label}")
    print(f"accuracy: {a:.1%}  ({c}/{n}, parse-fail {pf})\n")

    by_qtype = defaultdict(list)
    by_cat = defaultdict(list)
    for g in graded:
        by_qtype[g["question_type"]].append(g)
        by_cat[g["category"]].append(g)
    print("by question_type:")
    for k in sorted(by_qtype):
        a, n, c, pf = acc(by_qtype[k])
        print(f"  {k:14s} {a:6.1%}  ({c:4d}/{n:4d})")
    print("\nby category:")
    for k in sorted(by_cat):
        a, n, c, pf = acc(by_cat[k])
        print(f"  {str(k):26s} {a:6.1%}  ({c:4d}/{n:4d})")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
