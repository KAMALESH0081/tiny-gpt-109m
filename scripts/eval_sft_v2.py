"""Held-out tool and long-conversation accuracy of a fine-tuned v2 checkpoint.

Usage:
    python scripts/eval_sft_v2.py --checkpoint runs/sft_v2/last.pt \
        --data D:/tinygpt_data/v2/sft_v2 [--limit 100] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinygpt.config import ModelConfig
from tinygpt.eval.v2_eval import evaluate, load_dialogues
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint
from tinygpt.utils.device import resolve_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path, help="folder made by prepare_sft_v2.py")
    p.add_argument("--limit", type=int, default=0, help="conversations per set (0 = all)")
    p.add_argument("--device", default="auto")
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    ck = load_checkpoint(args.checkpoint)
    device = resolve_device(args.device, "auto").device
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    if device.type == "cuda":
        model.half()
    fmt = ChatFormat(BPETokenizer.load(args.data / "tokenizer.json"))
    reports = {}
    for path in sorted(args.data.glob("eval_*.jsonl")):
        name = path.stem.removeprefix("eval_")
        dialogues = load_dialogues(path)
        with torch.no_grad():
            reports[name] = evaluate(model, fmt, dialogues[: args.limit or None], device)
        print(name, json.dumps(reports[name]), flush=True)
    if args.json:
        args.json.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
