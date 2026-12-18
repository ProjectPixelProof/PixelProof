"""Shared model-loading + batched-generation helpers for the external
benchmark scripts. Mirrors the load/generate pattern in evaluate.py so
benchmark results are produced the same way as the held-out evaluation.

BENCH_BACKEND=vilasr swaps in ViLaSR inference behind the same two functions, so every
benchmark script and grader runs unchanged on a ViLaSR or GRPO checkpoint (--base = the
checkpoint path, no adapter). The grader then sees the content of the model's final <answer>
tag. Run it in the ViLaSR environment with VILASR_DIR pointing at a ViLaSR checkout with
../../grpo/vilasr_pixelproof.patch applied (see README.md). Optional: VILASR_MODE (tools or
text, default tools), VILASR_MAX_PIXELS (default 802816), VILASR_TEMPERATURE (default 0.75,
ViLaSR's own evaluation setting).
"""

import os
import sys
import time

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

BACKEND = os.environ.get("BENCH_BACKEND", "hf")
_GEN_CALLS = [0]  # per-batch counter so each sampled batch gets its own seed (GEN_SAMPLING)


def _load_vilasr(base: str, adapter: str | None, seed: int):
    if adapter:
        raise ValueError("BENCH_BACKEND=vilasr takes a merged checkpoint as --base, not an adapter")
    sys.path.insert(0, os.environ["VILASR_DIR"])
    from eval.vilasr_backend import ViLaSRBackend
    set_seed(seed)
    mode = os.environ.get("VILASR_MODE", "tools")
    print(f"loading ViLaSR backend ({mode} mode) from {base} ...")
    return ViLaSRBackend(base, mode=mode,
                         max_pixels=int(os.environ.get("VILASR_MAX_PIXELS", 802816)),
                         temperature=float(os.environ.get("VILASR_TEMPERATURE", 0.75)))


def load_model_and_processor(base: str, adapter: str | None, seed: int = 42):
    if BACKEND == "vilasr":
        return _load_vilasr(base, adapter, seed), None
    set_seed(seed)
    # HF_MAX_PIXELS (optional, Qwen-VL processors): cap image size, e.g. 401408
    max_pixels = os.environ.get("HF_MAX_PIXELS")
    processor = AutoProcessor.from_pretrained(base, **({"max_pixels": int(max_pixels)} if max_pixels else {}))
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "left"

    label = f"base {base} (bf16) + adapter {adapter}" if adapter else \
        f"base {base} (bf16), no adapter"
    print(f"loading {label} ...")
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print(f"loaded in {time.time() - t0:.0f}s")
    return model, processor


def generate_batch(model, processor, images: list[Image.Image], prompts: list[str],
                    max_new_tokens: int, chat_template_kwargs: dict | None = None,
                    prefills: list[str | None] | None = None,
                    return_hit_limit: bool = False):
    """prefills (optional, one per record): forces generation to continue from
    a fixed opening (e.g. "{" for a "{N}"-bracket answer format) instead of a
    free-form response, via continue_final_message - mechanically prevents a
    model from writing an explanation before its answer, which asking nicely
    or capping max_new_tokens tighter doesn't reliably do (a tight cap just
    truncates the explanation before any answer appears at all). Batches mixing
    prefilled and non-prefilled records aren't supported - split by prefill
    value before batching if needed.

    return_hit_limit=True additionally returns a per-row bool list: True if
    that row's own generated span never contains an EOS token (i.e. it was
    still actively generating when max_new_tokens cut the whole batch off),
    False if it emitted EOS naturally before the cap (HF's generate() keeps
    padding finished rows to the batch's max length, so checking for EOS
    anywhere in a row's own span is reliable regardless of what the rest of
    the batch is doing). Existing callers that don't pass this keep getting
    a plain list[str] back, unchanged."""
    if BACKEND == "vilasr":
        # prefills, max_new_tokens and chat kwargs don't apply to ViLaSR's own loop;
        # hit_limit = the model never produced a final <answer> tag
        outs = model.generate(images, prompts)
        decoded = [o["answer"] for o in outs]
        if not return_hit_limit:
            return decoded
        return decoded, ["<answer>" not in o["response"] for o in outs]
    convs = []
    for img, prompt, prefill in zip(images, prompts, prefills or [None] * len(images)):
        conv = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt},
        ]}]
        if prefill:
            conv.append({"role": "assistant", "content": [{"type": "text", "text": prefill}]})
        convs.append(conv)
    template_kwargs = dict(chat_template_kwargs or {})
    if prefills and any(prefills):
        template_kwargs["continue_final_message"] = True
    else:
        template_kwargs["add_generation_prompt"] = True
    inputs = processor.apply_chat_template(
        convs, tokenize=True, return_dict=True, return_tensors="pt", padding=True,
        **template_kwargs).to(model.device)
    # Opt-in sampling (default stays greedy): GEN_SAMPLING=gemma uses Gemma 4's recommended
    # settings (temperature 1.0, top_p 0.95, top_k 64); greedy decoding makes Gemma's long
    # thinking traces fall into repetition loops. GEN_SEED fixes the sampling seed (default 42).
    gen_kwargs = {"do_sample": False}
    if os.environ.get("GEN_SAMPLING") == "gemma":
        gen_kwargs = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
        torch.manual_seed(int(os.environ.get("GEN_SEED", "42")) + int(_GEN_CALLS[0]))
        _GEN_CALLS[0] += 1
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kwargs)
    generated = out[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(generated, skip_special_tokens=True)
    if prefills:
        decoded = [(p or "") + d for p, d in zip(prefills, decoded)]
    if not return_hit_limit:
        return decoded
    eos_ids = processor.tokenizer.eos_token_id
    if not isinstance(eos_ids, (list, tuple, set)):
        eos_ids = {eos_ids}
    else:
        eos_ids = set(eos_ids)
    # generate() also stops on generation_config's EOS ids (for Gemma 4 this includes
    # <end_of_turn>, id 106, which tokenizer.eos_token_id alone misses)
    gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if gc_eos is not None:
        eos_ids |= set(gc_eos) if isinstance(gc_eos, (list, tuple, set)) else {gc_eos}
    hit_limit = [not any(tok.item() in eos_ids for tok in row) for row in generated]
    return decoded, hit_limit


def run_batched(model, processor, records: list[dict], batch_size: int,
                 max_new_tokens: int, chat_template_kwargs: dict | None = None,
                 return_hit_limit: bool = False):
    """records must have 'image' (PIL.Image) and 'prompt' (str) keys, and may
    have a 'prefill' key (str, optional) - see generate_batch's docstring.
    Yields (record, raw_model_output) pairs in order, or (record,
    raw_model_output, hit_limit) triples if return_hit_limit=True - see
    generate_batch's docstring for what hit_limit means. Existing callers
    that don't pass this are unaffected."""
    t_start = time.time()
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        result = generate_batch(
            model, processor,
            [r["image"] for r in batch], [r["prompt"] for r in batch],
            max_new_tokens, chat_template_kwargs,
            [r.get("prefill") for r in batch],
            return_hit_limit=return_hit_limit)
        if return_hit_limit:
            texts, hit_limits = result
            for r, text, hit_limit in zip(batch, texts, hit_limits):
                yield r, text, hit_limit
        else:
            for r, text in zip(batch, result):
                yield r, text
        if (start // batch_size) % 10 == 0:
            done = start + len(batch)
            rate = done / max(time.time() - t_start, 1e-9)
            eta_min = (len(records) - done) / max(rate, 1e-9) / 60
            print(f"  {done}/{len(records)} ({rate:.2f} ex/s, eta {eta_min:.0f}m)", flush=True)
