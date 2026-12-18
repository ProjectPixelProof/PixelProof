"""Score external-benchmark results the way the paper reports them.

Reads <results-dir>/<prefix>_<benchmark>.jsonl for the 15 benchmarks and
prints one accuracy per benchmark plus their mean. Every benchmark is the
fraction of rows marked correct, except:

- DocVQA: ANLS on the first line of the reply.
- V*: scored on the questions where both this model and a reference model
  (normally the base model, --vstar-reference) gave a parseable answer, so a
  fine-tuned model is not credited or penalized for formatting changes alone.
  Without --vstar-reference, plain accuracy is reported.

Example (from examples/rq4):
    python -m pixelproof_sft.score --results-dir results --prefix gemma4_12b_main \\
        --vstar-reference results/gemma4_12b_base_vstar.jsonl
"""

import argparse
import json
from pathlib import Path

BENCHMARKS = ["mathvista", "naturalbench", "blink", "docvqa", "gqa", "aokvqa", "cvbench",
              "vsr", "blindtest", "vlmsarebiased", "puzzlevqa", "algopuzzlevqa", "pgm",
              "clevr", "vstar"]


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(row: dict) -> float:
    lines = (row.get("model_raw_output") or "").strip().splitlines()
    pred = (lines[0] if lines else "").strip().lower()
    best = 0.0
    for gold in row["answers"]:
        gold = gold.strip().lower()
        m = max(len(pred), len(gold))
        dist = levenshtein(pred, gold) / m if m else 0.0
        best = max(best, 1 - dist if dist < 0.5 else 0.0)
    return best


def parseable(row: dict) -> bool:
    """A parsed answer that is not a truncated preamble with a stray letter."""
    if row.get("parsed_answer") in (None, ""):
        return False
    raw = (row.get("model_raw_output") or "").strip().lower()
    if raw.startswith("based on"):
        return False
    if raw.startswith("the correct answer is") and len(raw) > 40:
        return False
    return True


def score(bench: str, rows: list[dict], vstar_reference: list[dict] | None) -> tuple[float, int]:
    if bench == "docvqa":
        return 100 * sum(map(anls, rows)) / len(rows), len(rows)
    if bench == "vstar" and vstar_reference is not None:
        ref = {r["question_id"]: r for r in vstar_reference}
        by_q = {r["question_id"]: r for r in rows}
        keep = [q for q in by_q if q in ref and parseable(by_q[q]) and parseable(ref[q])]
        return 100 * sum(bool(by_q[q]["correct"]) for q in keep) / len(keep), len(keep)
    return 100 * sum(bool(r["correct"]) for r in rows) / len(rows), len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--prefix", required=True, help="file prefix, e.g. gemma4_12b_main")
    ap.add_argument("--vstar-reference", default=None,
                    help="V* results of the reference (base) model for paired scoring")
    ap.add_argument("--json", default=None, help="also write the scores to this JSON file")
    args = ap.parse_args()

    ref = read_jsonl(Path(args.vstar_reference)) if args.vstar_reference else None
    scores = {}
    for bench in BENCHMARKS:
        path = Path(args.results_dir) / f"{args.prefix}_{bench}.jsonl"
        if not path.exists():
            print(f"{bench:14s}  missing ({path})")
            continue
        acc, n = score(bench, read_jsonl(path), ref)
        scores[bench] = {"score": round(acc, 2), "n": n}
        print(f"{bench:14s} {acc:6.2f}  (n={n})")
    if scores:
        mean = sum(s["score"] for s in scores.values()) / len(scores)
        print(f"{'mean':14s} {mean:6.2f}  over {len(scores)}/{len(BENCHMARKS)} benchmarks")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(scores, f, indent=1)


if __name__ == "__main__":
    main()
