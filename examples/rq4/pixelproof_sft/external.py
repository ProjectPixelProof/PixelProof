"""Training data for the comparison runs on existing datasets.

The paper compares fine-tuning on generated questions with fine-tuning on five
existing public datasets, converted to the same multiple-choice format:

| Source key     | Dataset (pinned revision)                       | Questions |
| -------------- | ----------------------------------------------- | --------- |
| ``vlmsblind``  | XAI/vlmsareblind, split ``valid``                | 8,016     |
| ``vlmsbiased`` | anvo25/vlms-are-biased, split ``main`` (v1)      | 2,784     |
| ``algopuzzle`` | declare-lab/AlgoPuzzleVQA, split ``data``        | 1,800     |
| ``msi``        | zwq2018/Multi-modal-Self-instruct (charts/tables)| 27,762    |
| ``cosyn``      | allenai/CoSyn-400K (all ten configs)             | 27,762    |

``external/<source>.jsonl.gz`` holds each converted question (question text,
answer options and answer) in training order. Only the images are fetched from
the original datasets. VLMs Are Blind, VLMs Are Biased and AlgoPuzzleVQA are
also external benchmarks, so these training sets are the benchmark questions
themselves.

The three row-indexed datasets locate each image by the row number in the
question's example id (``<source>:<row>``). MSI and CoSyn questions carry
``src``: the parquet file within the dataset repository and the row in it.
"""

import gzip
import json
from pathlib import Path

RQ4_DIR = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = RQ4_DIR / "external"

SOURCES = {
    "vlmsblind": {"dataset": "XAI/vlmsareblind", "split": "valid",
                  "revision": "8c9b35b2b1e5f718c29f683306a8885b32be9c66"},
    "vlmsbiased": {"dataset": "anvo25/vlms-are-biased", "split": "main",
                   "revision": "3761f9fd7163577534a7816c8bc1004035f2e2a0"},
    "algopuzzle": {"dataset": "declare-lab/AlgoPuzzleVQA", "split": "data",
                   "revision": "dc4b82f3817e5a4b89dad128f6d4eb0248c75072"},
    "msi": {"dataset": "zwq2018/Multi-modal-Self-instruct",
            "revision": "4ed589f359f44b50d92d6424aa89e69afd7d2892"},
    "cosyn": {"dataset": "allenai/CoSyn-400K",
              "revision": "86e46e1fd5e754d056169f0fb38f06c6997ff7de"},
}


def load_questions(source: str) -> list[dict]:
    with gzip.open(EXTERNAL_DIR / f"{source}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_example_ids(source: str) -> list[str]:
    return [q["example_id"] for q in load_questions(source)]


def _write_image(image_bytes: bytes, out_dir: Path, stem: str) -> str:
    """Store the original encoded image unchanged; the extension follows its format."""
    ext = ".png" if image_bytes[:8] == b"\x89PNG\r\n\x1a\n" else \
        ".jpg" if image_bytes[:2] == b"\xff\xd8" else ".img"
    image_file = f"images/external/{stem}{ext}"
    target = out_dir / image_file
    if not target.exists():
        target.write_bytes(image_bytes)
    return image_file


def _row_indexed(source: str, questions: list[dict]) -> dict[str, bytes]:
    from datasets import Image, load_dataset

    spec = SOURCES[source]
    ds = load_dataset(spec["dataset"], split=spec["split"], revision=spec["revision"])
    ds = ds.cast_column("image", Image(decode=False))
    images = ds["image"]
    return {q["example_id"]: images[int(q["example_id"].split(":")[1])]["bytes"]
            for q in questions}


def _by_location(source: str, questions: list[dict], image_column: str) -> dict[str, bytes]:
    """Images of questions located by ``src`` = [parquet file, row]."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    spec = SOURCES[source]
    by_file: dict[str, list[tuple[int, str]]] = {}
    for q in questions:
        path, row = q["src"]
        by_file.setdefault(path, []).append((row, q["example_id"]))
    out = {}
    for path, wanted in sorted(by_file.items()):
        local = hf_hub_download(spec["dataset"], path, repo_type="dataset",
                                revision=spec["revision"])
        column = pq.read_table(local, columns=[image_column]).column(image_column)
        for row, example_id in wanted:
            value = column[row].as_py()
            out[example_id] = value["bytes"] if isinstance(value, dict) else value
    return out


def prepare_external(sources: list[str], out_dir: Path) -> None:
    """Write external.jsonl and the images of the given sources into the cache."""
    image_dir = out_dir / "images" / "external"
    image_dir.mkdir(parents=True, exist_ok=True)
    index = out_dir / "external.jsonl"
    kept = {}
    if index.exists():
        with open(index) as f:
            for line in f:
                rec = json.loads(line)
                if rec["source"] not in sources:
                    kept[rec["example_id"]] = rec
    with open(index, "w") as f:
        for rec in kept.values():
            f.write(json.dumps(rec) + "\n")
        for source in sources:
            questions = load_questions(source)
            print(f"{source}: {len(questions)} questions, fetching images from "
                  f"{SOURCES[source]['dataset']}")
            if source in ("msi", "cosyn"):
                images = _by_location(source, questions, "image")
            else:
                images = _row_indexed(source, questions)
            for n, q in enumerate(questions):
                image_file = _write_image(images[q["example_id"]], out_dir, f"{source}_{n:06d}")
                f.write(json.dumps({
                    "example_id": q["example_id"],
                    "source": source,
                    "campaign_id": source,
                    "candidate_id": source,
                    "question": q["question"],
                    "candidates": q["candidates"],
                    "answer": q["answer"],
                    "image_file": image_file,
                }) + "\n")
            print(f"{source}: wrote {len(questions)} records")
