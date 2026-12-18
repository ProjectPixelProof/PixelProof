"""Training and test records for the fine-tuning experiments.

A split file (``splits/*.json``) lists the held-in (``train_tasks``) and
held-out (``test_tasks``) tasks of one experiment. Each task is one generated
world, identified by ``campaign_id`` and ``candidate_id``. The shared index
``splits/tasks.json`` gives every task's questions as ordered example ids
(stored as one ``record_id`` plus per-question ``scenes`` suffixes, joined with
``::``, or as a plain ``example_ids`` list). The questions and images themselves
come from the generated-question pool on the Hugging Face Hub, which ``prepare``
downloads once into a local cache:

    python -m pixelproof_sft.data prepare --dataset <hf-dataset-id> --out data/pool

``prepare`` keeps only the questions referenced by the split files, writes each
image once (named by its SHA-256), and records the rest in ``pool.jsonl``.
Training and evaluation then read records from that cache with
``task_records``, in exactly the order the split file lists them.
"""

import argparse
import json
from pathlib import Path

RQ4_DIR = Path(__file__).resolve().parents[1]
SPLITS_DIR = RQ4_DIR / "splits"
DEFAULT_POOL_DIR = RQ4_DIR / "data" / "pool"
POOL_CONFIG = "section1_all"


def resolve(path: str | Path) -> Path:
    """Resolve a path given relative to examples/rq4 (or absolute)."""
    p = Path(path)
    return p if p.is_absolute() else RQ4_DIR / p


def load_task_index() -> dict[str, list[str]]:
    """'<campaign_id>/<candidate_id>' -> ordered example ids."""
    with open(SPLITS_DIR / "tasks.json") as f:
        raw = json.load(f)
    return {key: entry["example_ids"] if "example_ids" in entry else
            [f"{entry['record_id']}::{scene}" for scene in entry["scenes"]]
            for key, entry in raw.items()}


def load_split(path: str | Path) -> dict:
    """A split file, with each task's ordered ``example_ids`` filled in."""
    with open(resolve(path)) as f:
        split = json.load(f)
    index = load_task_index()
    for key in ("train_tasks", "test_tasks"):
        for task in split[key]:
            task["example_ids"] = index[f"{task['campaign_id']}/{task['candidate_id']}"]
    return split


def load_pool(pool_dir: str | Path = DEFAULT_POOL_DIR) -> dict[str, dict]:
    """example_id -> record, from a cache written by ``prepare``."""
    pool_dir = resolve(pool_dir)
    index = pool_dir / "pool.jsonl"
    if not index.exists():
        raise SystemExit(
            f"{index} not found - run `python -m pixelproof_sft.data prepare "
            f"--dataset <hf-dataset-id> --out {pool_dir}` first")
    pool = {}
    with open(index) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                rec["image_path"] = str(pool_dir / rec["image_file"])
                pool[rec["example_id"]] = rec
    return pool


def task_records(tasks: list[dict], pool: dict[str, dict]) -> list[list[dict]]:
    """One list of records per task, in split order.

    Each record has the fields the training and evaluation code use:
    example_id, campaign_id, candidate_id, question, candidates, answer and
    image_path. Records are fresh copies, so callers may modify them.
    """
    out = []
    missing = []
    for task in tasks:
        recs = []
        for eid in task["example_ids"]:
            rec = pool.get(eid)
            if rec is None:
                missing.append(eid)
                continue
            recs.append({
                "example_id": eid,
                "campaign_id": task["campaign_id"],
                "candidate_id": task["candidate_id"],
                "question": rec["question"],
                "candidates": list(rec["candidates"]),
                "answer": rec["answer"],
                "image_path": rec["image_path"],
            })
        out.append(recs)
    if missing:
        raise SystemExit(f"{len(missing)} example_ids are not in the pool cache "
                         f"(first: {missing[0]}); re-run `prepare`")
    return out


def split_example_ids(split_paths: list[Path]) -> set[str]:
    ids: set[str] = set()
    for p in split_paths:
        split = load_split(p)
        for key in ("train_tasks", "test_tasks"):
            for task in split[key]:
                ids.update(task["example_ids"])
    return ids


def prepare(dataset: str, revision: str | None, out_dir: Path,
            split_paths: list[Path]) -> None:
    from datasets import Image, load_dataset

    wanted = split_example_ids(split_paths)
    print(f"{len(wanted)} questions referenced by {len(split_paths)} split files")
    ds = load_dataset(dataset, POOL_CONFIG, split="train", revision=revision)
    ds = ds.cast_column("image", Image(decode=False))
    ds = ds.filter(lambda batch: [e in wanted for e in batch["example_id"]],
                   batched=True)

    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    found = set()
    with open(out_dir / "pool.jsonl", "w") as f:
        for row in ds:
            image_file = f"images/{row['image_sha256']}.png"
            target = out_dir / image_file
            if not target.exists():
                target.write_bytes(row["image"]["bytes"])
            f.write(json.dumps({
                "example_id": row["example_id"],
                "campaign_id": row["campaign_id"],
                "candidate_id": row["candidate_id"],
                "question": row["question"],
                "candidates": list(row["answer_options"]),
                "answer": row["answer"],
                "image_file": image_file,
            }) + "\n")
            found.add(row["example_id"])
    missing = wanted - found
    print(f"wrote {len(found)} records to {out_dir / 'pool.jsonl'}")
    if missing:
        raise SystemExit(f"{len(missing)} referenced questions were not found in "
                         f"{dataset} (first: {sorted(missing)[0]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="download the questions used by the split files")
    p.add_argument("--dataset", required=True,
                   help="Hugging Face dataset id of the generated-question pool")
    p.add_argument("--revision", default=None, help="dataset revision (commit) to pin")
    p.add_argument("--out", default=str(DEFAULT_POOL_DIR))
    p.add_argument("--splits", nargs="*", default=None,
                   help="split files to cover (default: every file in splits/)")
    args = ap.parse_args()

    splits = [resolve(s) for s in args.splits] if args.splits else \
        sorted(p for p in SPLITS_DIR.glob("*.json") if p.name != "tasks.json")
    prepare(args.dataset, args.revision, resolve(args.out), splits)


if __name__ == "__main__":
    main()
