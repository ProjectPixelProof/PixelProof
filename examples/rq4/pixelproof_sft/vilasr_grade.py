"""Grade ViLaSR evaluation output on the PixelProof held-out questions (Sec. L.10).

Input: results.jsonl written by ViLaSR's eval/infer.py --dataset pixelproof (with
--input-file OUT/pixelproof.json from vilasr_data.py) or by eval/eval_pixelproof_textmode.py.
Each row carries example_id, candidates and answer_text plus ViLaSR's model_output and
conversations.

The content of the final <answer>...</answer> is graded with the same extract_answer used for
every other held-out result (grade.py), so accuracies are comparable with ``evaluate``. Also
reports ViLaSR's own strict normalized-exact score and the number of assistant turns.

    python -m pixelproof_sft.vilasr_grade --results RUN/results.jsonl --out RUN/graded.jsonl
"""

import argparse
import json
import re
from collections import defaultdict

from pixelproof_sft.grade import extract_answer

ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)


def strict_norm(text: str) -> str:
    return re.sub(r"^[\s\"'`*(\[]+|[\s\"'`*)\].,!:;]+$", "", str(text)).lower()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, nargs="+",
                    help="results.jsonl file(s); shards are concatenated")
    ap.add_argument("--out", required=True, help="graded jsonl to write")
    args = ap.parse_args()

    rows = [json.loads(line) for p in args.results for line in open(p) if line.strip()]
    graded, by_campaign = [], defaultdict(list)
    n_tag = n_strict = 0
    turns = []
    for r in rows:
        out = r.get("model_output", "") or ""
        m = ANSWER_RE.findall(out)
        n_tag += bool(m)
        answer = m[-1] if m else out
        parsed, method = extract_answer(answer, r["candidates"])
        n_strict += strict_norm(answer) == strict_norm(r["answer_text"])
        turns.append(sum(t.get("role") == "assistant" for t in r.get("conversations", [])))
        g = {"example_id": r["example_id"], "campaign_id": r["source"].split("/", 1)[1],
             "candidates": r["candidates"], "gt_answer": r["answer_text"],
             "image_path": r["image_path"][0], "model_raw_output": out,
             "parsed_answer": parsed, "parse_method": method,
             "correct": parsed is not None and parsed == r["answer_text"]}
        graded.append(g)
        by_campaign[g["campaign_id"]].append(g["correct"])

    with open(args.out, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")
    n = max(len(graded), 1)
    print(f"n={len(graded)}  accuracy = {sum(g['correct'] for g in graded) / n:.1%}")
    print(f"strict normalized exact = {n_strict / n:.1%}  |  has <answer> tag = {n_tag / n:.1%}")
    print(f"assistant turns per question: mean {sum(turns) / n:.2f}, "
          f"single-turn {sum(t <= 1 for t in turns) / n:.1%}")
    for c, v in sorted(by_campaign.items()):
        print(f"  {sum(v) / len(v):6.1%}  n={len(v):4d}  {c}")


if __name__ == "__main__":
    main()
