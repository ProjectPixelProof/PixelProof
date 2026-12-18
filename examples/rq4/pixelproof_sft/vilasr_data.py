"""Convert a PixelProof split into ViLaSR's reinforcement-learning data format (Sec. L.10).

ViLaSR's GRPO trainer (verl/utils/dataset_multimodal.py) reads one json row per question:

    {"question_id": 0, "question": "...", "answer": "...", "question_type": "pixelproof",
     "data_type": "vqa", "image_path": ["/abs/path.png"], "source": "...", "grid_size": null}

PixelProof answers are option texts, and most questions end with their own answer
instruction ("Answer red, green, or blue."). With ``--answer-format text`` (the default, used
in the paper) rows use the "pixelproof" question type that ../grpo/vilasr_pixelproof.patch adds
to ViLaSR: the question is passed through unchanged and the reward is a normalized exact match
of the text inside <answer></answer>. ``--answer-format letter`` instead uses ViLaSR's own
multiple-choice format, with the options lettered in order.

Each row also keeps ``example_id``, ``candidates`` and ``answer_text`` for grading.

    python -m pixelproof_sft.vilasr_data --split splits/main_seed42.json --out-dir data/vilasr

writes OUT/pixelproof_{train,test}.jsonl (training format), OUT/pixelproof.json (the test
questions in ViLaSR's evaluation format, for eval/infer.py --dataset pixelproof) and
OUT/summary.json. Run ``python -m pixelproof_sft.data prepare`` first.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from pixelproof_sft.data import DEFAULT_POOL_DIR, load_pool, load_split, task_records
from pixelproof_sft.train import balance_candidate_positions

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def to_vilasr_row(rec: dict, qid: int, answer_format: str) -> dict:
    cands = rec["candidates"]
    row = {
        "question_id": qid,
        "question": rec["question"],
        "data_type": "vqa",                      # single-image path in ViLaSR's dataset class
        "image_path": [str(Path(rec["image_path"]).resolve())],
        "source": f"pixelproof/{rec['campaign_id']}",
        "grid_size": None,                       # required by ViLaSR's trainer on every row (non-null only for mazes)
        "example_id": rec["example_id"],
        "candidates": cands,
        "answer_text": rec["answer"],
    }
    if answer_format == "letter":
        if len(cands) > len(LETTERS):
            raise ValueError(f"{rec['example_id']}: {len(cands)} candidates")
        row.update(question_type="multiple choice",
                   options=[f"{LETTERS[i]}) {c}" for i, c in enumerate(cands)],
                   answer=LETTERS[cands.index(rec["answer"])])
    else:
        row.update(question_type="pixelproof", answer=rec["answer"])
    return row


def to_eval_row(row: dict) -> dict:
    """ViLaSR evaluation row (eval/infer.py reads problem_type, not question_type)."""
    out = {k: v for k, v in row.items() if k != "question_type"}
    out["problem_type"] = row["question_type"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="split file, e.g. splits/main_seed42.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pool-dir", default=str(DEFAULT_POOL_DIR))
    ap.add_argument("--option-shuffle-seed", type=int, default=None,
                    help="rebalance the correct option's position in the training questions, as for SFT")
    ap.add_argument("--shuffle-seed", type=int, default=42, help="row order of the training file")
    ap.add_argument("--answer-format", choices=["text", "letter"], default="text")
    args = ap.parse_args()

    split = load_split(args.split)
    pool = load_pool(args.pool_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_rng = random.Random(args.option_shuffle_seed) if args.option_shuffle_seed is not None else None

    summary = {"split": args.split, "answer_format": args.answer_format,
               "option_shuffle_seed": args.option_shuffle_seed}
    qid = 0
    for part in ("train", "test"):
        rows = []
        for recs in task_records(split[f"{part}_tasks"], pool):
            if opt_rng is not None and part == "train":
                balance_candidate_positions(recs, opt_rng)
            for rec in recs:
                rows.append(to_vilasr_row(rec, qid, args.answer_format))
                qid += 1
        if part == "train":
            random.Random(args.shuffle_seed).shuffle(rows)
        with open(out_dir / f"pixelproof_{part}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary[part] = {
            "n": len(rows),
            "n_options": dict(Counter(len(r["candidates"]) for r in rows)),
            "answer_position": dict(sorted(Counter(r["candidates"].index(r["answer_text"]) for r in rows).items())),
        }
        print(part, summary[part])
        if part == "test":
            (out_dir / "pixelproof.json").write_text(json.dumps([to_eval_row(r) for r in rows]))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
