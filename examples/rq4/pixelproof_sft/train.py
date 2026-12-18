"""LoRA fine-tuning of a vision-language model on the held-in worlds of a split.

The model (Gemma 4 or Qwen3.8) is set by --config's model.id, the split by
data.split. Prompts, the chat template's keyword arguments and the answer
format come from --prompt-config, which must be the same file used to evaluate
the model. Only the answer tokens are trained (prompt and image tokens are
masked out of the loss). Held-out worlds are never loaded; the validation set
used to monitor the loss is carved from held-in questions.

model.turn_end_token selects the model's real turn-end string ('<turn|>\\n'
for Gemma 4, the default; '<|im_end|>\\n' for Qwen3.8). See VLMCollator for
why it must match exactly.

Example (from examples/rq4):
    python -m pixelproof_sft.train --config configs/train_gemma4_12b.yaml \\
        --prompt-config configs/prompt_gemma4.yaml

Pass --resume to continue from the last checkpoint in the output directory.
"""

import argparse
import os
import random

import yaml

from pixelproof_sft.data import DEFAULT_POOL_DIR, load_pool, load_split, resolve, task_records


def balance_candidate_positions(raw: list[dict], rng: random.Random) -> None:
    """Reassign each record's answer to a balanced-random position within its
    candidate list, grouped by the number of options within one world.

    "Balanced" means each position 0..n-1 gets exactly floor(m/n) or
    ceil(m/n) occurrences across the m records in the group (remainder
    positions chosen via rng, not always the first ones). This is stronger
    than plain per-example random placement, which can still leave a
    detectable skew in small groups from finite-sample noise. Which record
    gets which target position, and the order of the distractors that fill
    the remaining slots, are both shuffled independently.

    Mutates rec["candidates"] in place; rec["answer"] (the answer text) is
    unchanged, since grading matches the answer by string value, not index.
    Used for the answer-order experiment (data.option_shuffle_seed).
    """
    by_n: dict[int, list[dict]] = {}
    for rec in raw:
        by_n.setdefault(len(rec["candidates"]), []).append(rec)

    for n, group in by_n.items():
        if n < 2:
            continue
        m = len(group)
        base, remainder = divmod(m, n)
        positions = list(range(n))
        rng.shuffle(positions)
        target_positions = []
        for i, pos in enumerate(positions):
            target_positions.extend([pos] * (base + 1 if i < remainder else base))
        rng.shuffle(target_positions)

        for rec, target_pos in zip(group, target_positions):
            candidates = list(rec["candidates"])
            candidates.pop(candidates.index(rec["answer"]))
            rng.shuffle(candidates)
            candidates.insert(target_pos, rec["answer"])
            rec["candidates"] = candidates


def load_records(cfg: dict, prompt_cfg: dict, pool_dir) -> tuple[list[dict], list[dict]]:
    split = load_split(cfg["data"]["split"])
    pool = load_pool(pool_dir)
    option_shuffle_seed = cfg["data"].get("option_shuffle_seed")
    opt_rng = random.Random(option_shuffle_seed) if option_shuffle_seed is not None else None

    records = []
    for raw in task_records(split["train_tasks"], pool):
        if opt_rng is not None:
            balance_candidate_positions(raw, opt_rng)
        for rec in raw:
            options = prompt_cfg["options_join"].join(rec["candidates"])
            records.append({
                "example_id": rec["example_id"],
                "image_path": rec["image_path"],
                "prompt": prompt_cfg["template"].format(
                    question=rec["question"], options=options),
                "answer": rec["answer"],
            })
    rng = random.Random(cfg["data"]["shuffle_seed"])
    rng.shuffle(records)
    n_val = max(int(len(records) * cfg["data"]["val_fraction"]), 16)
    val, train = records[:n_val], records[n_val:]
    if cfg["data"]["max_train_examples"]:
        train = train[: cfg["data"]["max_train_examples"]]
    return train, val


class RecordDataset:
    def __init__(self, records: list[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


class VLMCollator:
    """Tokenize a batch of (image, prompt, answer) into masked-label tensors.

    Training sequences are built as generation-prompt text (which for Gemma 4
    ends with an empty '<|channel>thought\\n<channel|>' block, and for Qwen3.8
    with enable_thinking=False ends with an empty '<think>\\n\\n</think>\\n\\n'
    block) + answer + the model's real turn-end token, so they match exactly
    what evaluation asks the model to continue. The rendered-assistant-turn
    form of the chat template omits the empty thought/think block and would
    train a different distribution. chat_template_kwargs (e.g.
    enable_thinking: false for Qwen) must match what evaluation passes, and
    turn_end_token must be the model's actual turn-end string (Gemma 4:
    '<turn|>\\n', Qwen3.8: '<|im_end|>\\n'). Getting either wrong trains the
    model to treat literal placeholder text as the stop signal instead of the
    real one.
    """

    def __init__(self, processor, chat_template_kwargs: dict | None = None,
                 turn_end_token: str = "<turn|>\n"):
        self.processor = processor
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.turn_end_token = turn_end_token

    def __call__(self, batch: list[dict]):
        from PIL import Image

        texts, images, prompt_lens = [], [], []
        for rec in batch:
            img = Image.open(rec["image_path"]).convert("RGB")
            conv = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": rec["prompt"]},
            ]}]
            prompt_text = self.processor.apply_chat_template(
                [conv], add_generation_prompt=True, tokenize=False,
                **self.chat_template_kwargs)[0]
            # processor(text=...) tokenizes identically to the chat template,
            # so this length is the exact number of tokens to mask
            n_prompt = len(self.processor(
                text=[prompt_text], images=[[img]])["input_ids"][0])
            texts.append(prompt_text + rec["answer"] + self.turn_end_token)
            images.append([img])
            prompt_lens.append(n_prompt)

        inputs = self.processor(text=texts, images=images,
                                return_tensors="pt", padding=True)
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        for i, n in enumerate(prompt_lens):
            labels[i, :n] = -100
        inputs["labels"] = labels
        return inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="training config (configs/train_*.yaml)")
    parser.add_argument("--prompt-config", required=True,
                        help="prompt config (configs/prompt_*.yaml); must match the one "
                             "used to evaluate the model")
    parser.add_argument("--pool", default=str(DEFAULT_POOL_DIR),
                        help="question cache written by `python -m pixelproof_sft.data prepare`")
    parser.add_argument("--split", default=None, help="override data.split")
    parser.add_argument("--max-train-examples", type=int, default=None,
                        help="override data.max_train_examples (data-size experiment)")
    parser.add_argument("--option-shuffle-seed", type=int, default=None,
                        help="override data.option_shuffle_seed (answer-order experiment)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None,
                        help="override training.gradient_accumulation_steps")
    parser.add_argument("--output-dir", default=None, help="override output.dir")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with open(resolve(args.config)) as f:
        cfg = yaml.safe_load(f)
    with open(resolve(args.prompt_config)) as f:
        eval_cfg = yaml.safe_load(f)
    if args.split:
        cfg["data"]["split"] = args.split
    if args.max_train_examples is not None:
        cfg["data"]["max_train_examples"] = args.max_train_examples
    if args.option_shuffle_seed is not None:
        cfg["data"]["option_shuffle_seed"] = args.option_shuffle_seed
    if args.gradient_accumulation_steps is not None:
        cfg["training"]["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.output_dir:
        cfg["output"]["dir"] = args.output_dir

    out_dir = resolve(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    wb = cfg.get("wandb", {})
    use_wandb = bool(wb.get("enabled"))
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", wb.get("project", "pixelproof-sft"))
        if wb.get("run_name"):
            os.environ.setdefault("WANDB_NAME", wb["run_name"])

    train_recs, val_recs = load_records(cfg, eval_cfg["prompt"], args.pool)
    print(f"{len(train_recs)} train / {len(val_recs)} val examples "
          f"from {cfg['data']['split']}")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(cfg["training"]["seed"])
    # model.max_pixels (optional, Qwen-VL processors) caps the image size, as for Qwen2.5-VL-7B
    processor = AutoProcessor.from_pretrained(
        cfg["model"]["id"],
        **({"max_pixels": cfg["model"]["max_pixels"]} if cfg["model"].get("max_pixels") else {}))
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "right"

    model_kwargs = {"dtype": torch.bfloat16, "device_map": "auto"}
    if cfg["model"].get("attn_implementation"):
        model_kwargs["attn_implementation"] = cfg["model"]["attn_implementation"]
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"]["id"], **model_kwargs)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"], bias="none",
        target_modules=cfg["lora"]["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    t = cfg["training"]
    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=float(t["learning_rate"]),
        lr_scheduler_type=t["lr_scheduler_type"],
        warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"],
        logging_steps=t["logging_steps"],
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"],
        dataloader_num_workers=t["dataloader_num_workers"],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to=["wandb"] if use_wandb else [],
        run_name=wb.get("run_name") if use_wandb else None,
        seed=t["seed"],
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=RecordDataset(train_recs),
        eval_dataset=RecordDataset(val_recs),
        data_collator=VLMCollator(
            processor,
            chat_template_kwargs=eval_cfg["prompt"].get("chat_template_kwargs", {}),
            turn_end_token=cfg["model"].get("turn_end_token", "<turn|>\n")),
    )
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(str(out_dir / "adapter_final"))
    processor.save_pretrained(str(out_dir / "adapter_final"))
    print(f"saved final adapter -> {out_dir / 'adapter_final'}")


if __name__ == "__main__":
    main()
