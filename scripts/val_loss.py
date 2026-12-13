"""Evaluate validation loss for one or more PEFT checkpoints.

Run from the X-VLA repository root (so `models` and `datasets` are importable):
    python scripts/val_loss.py --base /path/to/X-VLA-WidowX \
        --ckpt-dir runnings/bridge_lora_only --ckpts ckpt-200 ckpt-1000 \
        --val-meta BridgeData/bridge_val_meta_v2.json \
        --out runnings/bridge_lora_only/val_loss_r3.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from datasets import create_dataloader
from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor


@torch.no_grad()
def eval_loss(model, processor, val_meta: str, batch_size: int = 4) -> tuple[float, int]:
    dataloader = create_dataloader(
        batch_size=batch_size,
        metas_path=val_meta,
        num_actions=model.num_actions,
        action_mode=model.action_mode,
        training=False,
    )
    model.eval()
    total, n = 0.0, 0
    for batch in dataloader:
        lang = processor.encode_language(batch["language_instruction"])
        batch.pop("language_instruction", None)
        inputs = {**batch, **lang}
        inputs = {k: v.cuda(non_blocking=True) for k, v in inputs.items()}
        loss = sum(model(**inputs).values())
        total += loss.item() * inputs["proprio"].shape[0]
        n += inputs["proprio"].shape[0]
    model.train()
    return total / max(1, n), n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Base model directory or HF id")
    parser.add_argument("--ckpt-dir", required=True, help="Directory containing ckpt-* folders")
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--val-meta", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    processor = XVLAProcessor.from_pretrained(args.base)
    results = {}
    for name in args.ckpts:
        model = XVLA.from_pretrained(args.base).cuda()
        model = PeftModel.from_pretrained(model, str(Path(args.ckpt_dir) / name))
        loss, n = eval_loss(model, processor, args.val_meta, args.batch_size)
        results[name] = {"loss": loss, "samples": n}
        print(f"{name}: loss={loss:.4f} (n={n})", flush=True)
        del model
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
