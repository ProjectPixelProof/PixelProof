"""Merge a trained LoRA adapter into its base model and save the result in bfloat16.

The merged directory is a full checkpoint, used as the starting model for GRPO after SFT
(Sec. L.10) and as --base for evaluation without --adapter.

    python -m pixelproof_sft.merge_adapter --base Qwen/Qwen2.5-VL-7B-Instruct \\
        --adapter runs/qwen2_5_vl_7b-main/adapter_final --out runs/qwen2_5_vl_7b-main/merged
"""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"loading base {args.base} in bf16 ...")
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu")
    print(f"applying adapter {args.adapter} ...")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    print(f"saving merged model -> {args.out}")
    model.save_pretrained(args.out, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    # keep the base model's own generation settings and chat template
    for name in ("generation_config.json", "chat_template.json"):
        src = Path(args.base) / name
        if not src.exists():
            try:
                src = Path(hf_hub_download(args.base, name))
            except Exception:
                continue
        shutil.copy(src, Path(args.out) / name)


if __name__ == "__main__":
    main()
