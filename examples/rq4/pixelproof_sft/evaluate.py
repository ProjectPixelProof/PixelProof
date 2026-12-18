"""Evaluate a base model or a LoRA adapter on the held-out worlds of a split.

Runs every held-out question through the same prompt and greedy decoding used
for training (--prompt-config), grades each reply with grade.extract_answer,
writes one JSON line per question, and prints overall, per-profile and
per-world accuracy with parse-failure counts.

Example (from examples/rq4):
    python -m pixelproof_sft.evaluate --split splits/main_seed42.json \\
        --base google/gemma-4-12B-it --adapter runs/gemma4-12b-main/adapter_final \\
        --prompt-config configs/prompt_gemma4.yaml --batch-size 4 \\
        --out runs/gemma4-12b-main/test_task_eval_seed42.jsonl
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import yaml

from pixelproof_sft.data import DEFAULT_POOL_DIR, load_pool, load_split, resolve, task_records
from pixelproof_sft.grade import extract_answer
from pixelproof_sft.train import balance_candidate_positions


def profile(campaign_id: str) -> str:
    """The discovery profile a world came from (last part of its campaign id)."""
    for p in ("correspondence", "measurement", "prior_conflict", "reveal_declared_transform",
              "reveal_global_structure", "search", "state_tracking", "topology", "tracing"):
        if campaign_id.endswith(p):
            return p
    return campaign_id


def load_test_records(split: dict, pool: dict, prompt_cfg: dict,
                      option_shuffle_seed: int | None = None) -> list[dict]:
    import random

    opt_rng = random.Random(option_shuffle_seed) if option_shuffle_seed is not None else None
    recs = []
    for raw in task_records(split["test_tasks"], pool):
        if opt_rng is not None:
            balance_candidate_positions(raw, opt_rng)
        for r in raw:
            options = prompt_cfg["options_join"].join(r["candidates"])
            recs.append({
                "example_id": r["example_id"],
                "campaign_id": r["campaign_id"],
                "candidate_id": r["candidate_id"],
                "candidates": r["candidates"],
                "gt_answer": r["answer"],
                "image_path": r["image_path"],
                "prompt": prompt_cfg["template"].format(
                    question=r["question"], options=options),
            })
    recs.sort(key=lambda r: r["example_id"])
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="split file (splits/*.json)")
    ap.add_argument("--base", required=True, help="base model id, e.g. google/gemma-4-12B-it")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter directory; omit to evaluate the base model")
    ap.add_argument("--prompt-config", required=True,
                    help="prompt config (configs/prompt_*.yaml); must match training")
    ap.add_argument("--pool", default=str(DEFAULT_POOL_DIR),
                    help="question cache written by `python -m pixelproof_sft.data prepare`")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-pixels", type=int, default=None,
                    help="cap the image size for Qwen-VL processors (401408 for Qwen2.5-VL-7B)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="sample at this temperature (top_p 0.9) instead of the config's greedy "
                         "decoding; the reinforcement-learning comparison uses 0.75")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the config's seed, for independent sampled repeats")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True, help="output JSONL (one graded row per question)")
    ap.add_argument("--option-shuffle-seed", type=int, default=None,
                    help="rebalance answer positions with this seed; use the same seed "
                         "the adapter was trained with (answer-order experiment)")
    args = ap.parse_args()

    split = load_split(args.split)
    with open(resolve(args.prompt_config)) as f:
        eval_cfg = yaml.safe_load(f)
    recs = load_test_records(split, load_pool(args.pool), eval_cfg["prompt"],
                             args.option_shuffle_seed)
    if args.limit:
        recs = recs[: args.limit]
    print(f"{len(recs)} held-out questions from {args.split}")

    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

    set_seed(args.seed if args.seed is not None else eval_cfg["runtime"]["seed"])
    processor = AutoProcessor.from_pretrained(
        args.base, **({"max_pixels": args.max_pixels} if args.max_pixels else {}))
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = eval_cfg["generation"]["padding_side"]

    label = f"base {args.base} (bf16) + adapter {args.adapter}" if args.adapter else \
        f"base {args.base} (bf16), no adapter"
    print(f"loading {label} ...")
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(f"loaded in {time.time() - t0:.0f}s")

    gen_kwargs = {"max_new_tokens": eval_cfg["generation"]["max_new_tokens"],
                  "do_sample": eval_cfg["generation"]["do_sample"]}
    if args.temperature is not None:
        gen_kwargs.update(do_sample=True, temperature=args.temperature, top_p=0.9)  # top_p as in ViLaSR's eval
    bs = args.batch_size
    graded = []
    t_start = time.time()
    for start in range(0, len(recs), bs):
        batch = recs[start:start + bs]
        convs = []
        for r in batch:
            img = Image.open(r["image_path"]).convert("RGB")
            convs.append([{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": r["prompt"]},
            ]}])
        inputs = processor.apply_chat_template(
            convs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
            **eval_cfg["prompt"].get("chat_template_kwargs", {})).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        texts = processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, text in zip(batch, texts):
            pred, method = extract_answer(text, r["candidates"])
            row = {k: v for k, v in r.items() if k != "image_path"}
            graded.append({**row, "model_raw_output": text, "parsed_answer": pred,
                           "parse_method": method,
                           "correct": pred is not None
                           and pred.lower() == r["gt_answer"].lower()})
        if (start // bs) % 20 == 0:
            done = start + len(batch)
            rate = done / max(time.time() - t_start, 1e-9)
            print(f"  {done}/{len(recs)} ({rate:.1f} ex/s, "
                  f"eta {(len(recs) - done) / max(rate, 1e-9) / 60:.0f}m)", flush=True)

    out_path = resolve(args.out)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")

    def acc(items):
        c = sum(x["correct"] for x in items)
        ch = sum(1 / len(x["candidates"]) for x in items) / len(items)
        pf = sum(x["parsed_answer"] is None for x in items)
        return c / len(items), len(items), c, ch, pf

    a, n, c, ch, pf = acc(graded)
    print(f"\n=== {'adapter ' + args.adapter if args.adapter else 'base model ' + args.base}")
    print(f"held-out accuracy: {a:.1%}  ({c}/{n}, chance {ch:.1%}, parse-fail {pf})\n")
    by_profile = defaultdict(list)
    by_world = defaultdict(list)
    for g in graded:
        by_profile[profile(g["campaign_id"])].append(g)
        by_world[f'{g["campaign_id"]}::{g["candidate_id"]}'].append(g)
    print("per profile:")
    for k in sorted(by_profile):
        a, n, c, ch, pf = acc(by_profile[k])
        print(f"  {k:26s} {a:6.1%}  ({c:4d}/{n:4d})")
    print("\nper world:")
    for k in sorted(by_world):
        a, n, c, ch, pf = acc(by_world[k])
        print(f"  {a:6.1%}  ({c:4d}/{n:4d})  {k}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
