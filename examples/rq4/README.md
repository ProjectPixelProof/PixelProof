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
| `splits/` | The held-in and held-out worlds of each experiment (below), plus `tasks.json` and `tasks_section3.json`, the ordered question ids of every world |
| `configs/` | The LoRA recipe for each model (`train_*.yaml`) and the prompt and decoding settings shared by training and evaluation (`prompt_*.yaml`) |
| `pixelproof_sft/` | Data preparation, training, held-out evaluation, the 15 benchmark scripts, and scoring |
| `external/` | The questions of the five existing datasets used for comparison, converted to multiple choice; images are fetched from the original datasets |
| `run.sh` | One entry point for each step |
| `grpo/` | The changes to ViLaSR used for reinforcement learning (Sec. L.10) and the package versions of its environment |

| Split | Held-out worlds |
| --- | --- |
| `main_seed42` | 45 worlds drawn with seed 42; used for the main results, the data-size runs and the answer-order runs |
| `main_seed101`, `main_seed102`, `main_seed103` | The main split re-drawn with another seed |
| `lopo_<profile>` | Every world from one discovery profile (nine splits, one per profile) |
| `baseline_msi`, `baseline_cosyn`, `baseline_blind_biased`, `baseline_blind_biased_algo` | The 45 held-out worlds of `main_seed42`, with training on existing datasets instead (below) |
| `section3_seed42`, `section3_seed101`, `section3_seed102`, `section3_seed103` | 50 worlds from model-feedback-steered discovery (§4.5), drawn with each seed; training and test questions both come from that experiment |

## Install

From the repository root:

```bash
uv sync --locked --extra finetune
```

All `run.sh` paths below are relative to `examples/rq4`.

## Prepare the questions

The questions and images are downloaded once from the Hugging Face Hub, from the public
[BlindLoop-Generations](https://huggingface.co/datasets/taesiri/BlindLoop-Generations)
(the generated questions) and
[PixelProof-Difficulty-Feedback](https://huggingface.co/datasets/PixelProof/PixelProof-Difficulty-Feedback)
(for the `section3_*` splits) datasets, each pinned to the version used in the paper:

```bash
uv run --extra finetune bash examples/rq4/run.sh prepare
```

This keeps only the questions the split files use (29,442 generated and 79,419 section-3
questions) and writes them to `examples/rq4/data/pool/`, which git ignores. Reading the
generated questions means downloading the whole `section1_all` configuration once, which
takes a while.

The `baseline_*` splits also fetch images from the original datasets: VLMs Are Blind,
VLMs Are Biased (v1), AlgoPuzzleVQA, Multi-modal Self-Instruct (about 3 GB) and
CoSyn-400K (about 68 GB, since its images are spread across the whole dataset). Leave
them out with `--splits` if you do not need them.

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
| Answer order | `--option-shuffle-seed 43`; pass the same `--option-shuffle-seed 43` to `eval` (Gemma 4 12B: with `--gradient-accumulation-steps 16`) |
| Existing datasets instead of generated questions | `--split splits/baseline_msi.json`; `--split splits/baseline_cosyn.json`, `splits/baseline_blind_biased.json` or `splits/baseline_blind_biased_algo.json` with `--gradient-accumulation-steps 16`; evaluate on `splits/main_seed42.json` |
| Model-feedback-steered worlds | `--split splits/section3_seed42.json` (or 101, 102, 103) with `--max-train-examples 32560`; evaluate on the same split |

Give each run its own `--output-dir`.

Gemma 4 31B and Qwen3.8-27B used the recipe's 8 accumulation steps for every
experiment. These Gemma 4 12B runs used 16 instead: `main_seed102`, `main_seed103`,
the answer-order run, the leave-one-profile-out splits, the data-size runs and the `baseline_cosyn`,
`baseline_blind_biased` and `baseline_blind_biased_algo` runs. For the repeated
leave-one-profile-out runs with other training seeds, copy the config, set both
`training.seed` and `data.shuffle_seed` to the new seed (43, 44, 45 or 46), and pass
`--gradient-accumulation-steps 16`.

`eval` uses `--batch-size 4` by default; most results in the paper were evaluated with
`--batch-size 8`. Greedy outputs can change slightly with batch size because of padding.

The `baseline_blind_biased` and `baseline_blind_biased_algo` training sets are the
questions of the VLMs Are Blind, VLMs Are Biased and AlgoPuzzleVQA benchmarks themselves,
so those benchmarks are not held out for these runs.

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

## Reinforcement learning

The GRPO runs (Sec. L.10) train Qwen2.5-VL-7B-Instruct with the reinforcement-learning
trainer of [ViLaSR](https://github.com/AntResearchNLP/ViLaSR), which builds on
[EasyR1](https://github.com/hiyouga/EasyR1) and [verl](https://github.com/volcengine/verl).
`grpo/vilasr_pixelproof.patch` adds what PixelProof needs to ViLaSR at commit `61669c0`:

- a `pixelproof` question type. The question is passed through unchanged, since it already
  says how to answer, and the reward scores the text inside `<answer></answer>` by exact
  match after normalizing case and punctuation: 0.5 for a correct answer, plus 0.5 if the
  response also follows ViLaSR's reasoning-then-answer format;
- a text-only mode (`MODE=text`): one reasoning generation per question, without ViLaSR's
  drawing tools. This is the mode used in the paper;
- `train/rl/train_grpo_pixelproof.sh`, the launch script, with options for 40 GB GPUs;
- `eval/vilasr_backend.py` and `eval/eval_pixelproof_textmode.py`, for evaluating the
  resulting checkpoints.

Set up ViLaSR in its own environment (Python 3.10; `grpo/requirements_vilasr.txt` lists the
exact package versions, plus flash-attn 2.7.4.post1):

```bash
git clone https://github.com/AntResearchNLP/ViLaSR && cd ViLaSR
git checkout 61669c0 && git apply /path/to/examples/rq4/grpo/vilasr_pixelproof.patch
pip install -r /path/to/examples/rq4/grpo/requirements_vilasr.txt
```

Convert the training and held-out questions to ViLaSR's format, from `examples/rq4` with
the questions prepared as above:

```bash
uv run --extra finetune python -m pixelproof_sft.vilasr_data \
  --split splits/main_seed42.json --out-dir data/vilasr
```

Then train from the ViLaSR checkout. The paper's runs used six 80 GB A100s:

```bash
MODE=text MODEL=Qwen/Qwen2.5-VL-7B-Instruct DATA_DIR=/path/to/examples/rq4/data/vilasr \
SAVE_DIR=/path/to/grpo NGPU=6 MAX_PIXELS=401408 KEEP_EXPANDABLE_SEGMENTS=0 SAVE_FREQ=25 \
bash train/rl/train_grpo_pixelproof.sh
python utils/model_merger.py --local_dir /path/to/grpo/global_step_1000/actor
```

The remaining settings (learning rate 1e-6, 8 rollouts per question at temperature 1.0,
responses of up to 4,096 tokens, no KL penalty) come from ViLaSR's `train/rl/config_grpo.yaml`
and the launch script, whose header lists the other options. One epoch is 1,156 steps; the
paper evaluates the checkpoint at step 1,000. `utils/model_merger.py` (part of ViLaSR) writes
that checkpoint in Hugging Face format to `global_step_1000/actor/huggingface`.

For GRPO after SFT, first train `configs/train_qwen2_5_vl_7b.yaml` with
`configs/prompt_qwen2_5_vl.yaml` as for the other models, merge the adapter into the base
model, and pass the merged directory as `MODEL`, with `MAX_STEPS=500`; the paper evaluates
the checkpoint at step 500:

```bash
uv run --extra finetune python -m pixelproof_sft.merge_adapter --base Qwen/Qwen2.5-VL-7B-Instruct \
  --adapter runs/qwen2_5_vl_7b-main/adapter_final --out runs/qwen2_5_vl_7b-main/merged
```

All four models in the comparison (base, SFT, GRPO, SFT then GRPO) are evaluated the same way:
one-word answers with the usual prompt, sampled at temperature 0.75, averaged over seeds 1, 2
and 3. For the SFT model pass `--adapter`; for the GRPO checkpoints pass the converted
checkpoint as `--base`:

```bash
for seed in 1 2 3; do
  uv run --extra finetune bash examples/rq4/run.sh eval --split splits/main_seed42.json \
    --base /path/to/grpo/global_step_1000/actor/huggingface \
    --prompt-config configs/prompt_qwen2_5_vl.yaml --batch-size 8 --max-pixels 401408 \
    --temperature 0.75 --seed $seed --out results/grpo_heldout_seed$seed.jsonl
done
```

The external benchmarks use `bench` as for the other models, with `BATCH_SIZE=8` and images at
full resolution.

The patch also contains what is needed to evaluate checkpoints with ViLaSR's own reasoning
format, which the paper does not use: `eval/eval_pixelproof_textmode.py` or ViLaSR's
`eval/infer.py --dataset pixelproof` on `data/vilasr/pixelproof.json`, graded with
`python -m pixelproof_sft.vilasr_grade`, and `BENCH_BACKEND=vilasr` for the benchmark scripts
(see `pixelproof_sft/benchmarks/bench_common.py`).
