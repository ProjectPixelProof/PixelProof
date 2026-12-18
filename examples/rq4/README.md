# Training on generated questions

**Paper:** §4.7 (experiment and results).

This experiment tests whether questions from generated worlds improve open-weight
vision-language models. Each model is fine-tuned with LoRA on the questions of some
worlds, then evaluated on questions from worlds it never saw and on 15 external
benchmarks. The models are Gemma 4 12B, Gemma 4 31B and Qwen3.8-27B.

A CUDA GPU is required. Gemma 4 12B trains on one 40 GB GPU; Gemma 4 31B and
Qwen3.8-27B are split across several GPUs automatically.

## What is included

| Path | Contents |
| --- | --- |
| `splits/` | The held-in and held-out worlds of each experiment (below), plus `tasks.json`, the ordered question ids of every world |
| `configs/` | The LoRA recipe for each model (`train_*.yaml`) and the prompt and decoding settings shared by training and evaluation (`prompt_*.yaml`) |
| `pixelproof_sft/` | Data preparation, training, held-out evaluation, the 15 benchmark scripts, and scoring |
| `run.sh` | One entry point for each step |

| Split | Held-out worlds |
| --- | --- |
| `main_seed42` | 45 worlds drawn with seed 42; used for the main results, the data-size runs and the answer-order runs |
| `main_seed101`, `main_seed102`, `main_seed103` | The main split re-drawn with another seed |
| `lopo_<profile>` | Every world from one discovery profile (nine splits, one per profile) |

Fine-tuning on the external comparison datasets and the reinforcement-learning runs are
not included yet.

## Install

From the repository root:

```bash
uv sync --locked --extra finetune
```

All `run.sh` paths below are relative to `examples/rq4`.

## Prepare the questions

The questions and images are downloaded once from the generated-question dataset on the
Hugging Face Hub. Pass its id with `--dataset`:

```bash
uv run --extra finetune bash examples/rq4/run.sh prepare --dataset <hf-dataset-id>
```

This keeps only the questions the split files use (29,442) and writes them to
`examples/rq4/data/pool/`, which git ignores. Add `--revision <commit>` to pin a dataset
version.

## Train and evaluate one model

```bash
uv run --extra finetune bash examples/rq4/run.sh train \
  --config configs/train_gemma4_12b.yaml --prompt-config configs/prompt_gemma4.yaml
uv run --extra finetune bash examples/rq4/run.sh eval \
  --split splits/main_seed42.json --base google/gemma-4-12B-it \
  --adapter runs/gemma4_12b-main/adapter_final --prompt-config configs/prompt_gemma4.yaml \
  --out runs/gemma4_12b-main/test_task_eval_seed42.jsonl
```

Training writes checkpoints and the final adapter to `examples/rq4/runs/<name>/`.
Evaluation prints held-out accuracy overall, per profile and per world, and writes one
graded row per question. Leave out `--adapter` to evaluate the base model. For
Qwen3.8-27B use `configs/train_qwen3_8_27b.yaml` with `configs/prompt_qwen3_8.yaml`; for
Gemma 4 31B use `configs/train_gemma4_31b.yaml` with `configs/prompt_gemma4.yaml`.

## Run the other experiments

Each experiment reuses the recipe with one change, passed to `train`:

| Experiment | Change |
| --- | --- |
| Other held-out worlds | `--split splits/main_seed101.json` (or 102, 103); evaluate on the same split |
| Leave one profile out | `--split splits/lopo_<profile>.json`; evaluate on the same split |
| Data size | `--max-train-examples 2646` (or 5292, 18900; omit for all 27,196) with `--gradient-accumulation-steps 16` |
| Answer order | `--option-shuffle-seed 43`; pass the same `--option-shuffle-seed 43` to `eval` |

Give each run its own `--output-dir`.

## External benchmarks

```bash
uv run --extra finetune bash examples/rq4/run.sh bench \
  google/gemma-4-12B-it runs/gemma4_12b-main/adapter_final results gemma4_12b_main
uv run --extra finetune bash examples/rq4/run.sh bench \
  google/gemma-4-12B-it none results gemma4_12b_base vstar
uv run --extra finetune bash examples/rq4/run.sh score \
  --results-dir results --prefix gemma4_12b_main \
  --vstar-reference results/gemma4_12b_base_vstar.jsonl
```

`bench` runs all 15 benchmarks, or only the ones listed after the prefix, and writes
`results/<prefix>_<benchmark>.jsonl`. Pass `none` as the adapter for the base model.
The benchmarks are MathVista, NaturalBench, BLINK, DocVQA, GQA, A-OKVQA, CV-Bench, VSR,
VLMs Are Blind, VLMs Are Biased, PuzzleVQA, AlgoPuzzleVQA, PGM, CLEVR and V*. Each is
downloaded from the Hugging Face Hub on first use. For Qwen3.8-27B, thinking is turned
off for every benchmark except MathVista, as in the paper.

`score` reports one score per benchmark and their mean. DocVQA uses ANLS. V* counts only
questions that both the scored model and the reference model answered in a parseable
form; run the base model on V* first and pass its file as `--vstar-reference`.
