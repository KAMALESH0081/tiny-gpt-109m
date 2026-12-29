"""Build the packed v2 fine-tuning set (PLAN.md phase 5): generated and mostly mixed conversations,
some up to 4,096 tokens long, with stories from TinyStoriesInstruct inside them.

Usage:
    python scripts/prepare_sft_v2.py --tokenizer D:/tinygpt_data/v2/tokenizer/tok16k_v2.json \
        --raw D:/tinygpt_data/raw_sft --out D:/tinygpt_data/v2/sft_v2

--raw holds tsi_train_head.txt and tsi_valid_head.txt (scripts/fetch_sft_data.py).

Writes train.*.npy and four validation sets: val_tools (same distribution), val_heldout (things,
parameters and wordings never trained on), val_long and val_long_heldout (long histories), plus the
evaluation dialogues as eval_<name>.jsonl, meta.json and tokenizer.json.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from tinygpt.posttrain.chat import ChatFormat, Message, Rendered
from tinygpt.posttrain.packing import pack
from tinygpt.posttrain.real_data import parse_stories, story_dialogue
from tinygpt.posttrain.sft_data import write_split
from tinygpt.posttrain.toolgen import Dialogue, Gen
from tinygpt.tokenizer import BPETokenizer

# Separate streams: training, then one per evaluation set.
SEEDS = {"train": 1, "tools": 2, "heldout": 3, "long": 4, "long_heldout": 5}
# Long conversations: estimated target lengths. The estimate is rough; a longer one is dropped.
LONG_TARGETS = (1000, 3400)


def key(d: Dialogue) -> tuple:
    return tuple((m.role, m.content) for m in d.messages)


def stories_from(path: Path) -> list[list[Message]]:
    """[request, story] pairs (v1's system prompt, the first message, is dropped)."""
    records = parse_stories(path.read_bytes().decode("utf-8"))
    return [story_dialogue(r)[1:] for r in records]


def generate(name: str, n: int, n_long: int, stories: list) -> list[Dialogue]:
    gen = Gen(SEEDS[name], heldout=name.endswith("heldout"), stories=stories)
    lengths = random.Random(SEEDS[name])
    out = [gen.conversation() for _ in range(n)]
    out += [gen.long_conversation(lengths.randint(*LONG_TARGETS)) for _ in range(n_long)]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seq-len", type=int, default=4096, help="a row holds seq_len + 1 tokens")
    p.add_argument("--conversations", type=int, default=100_000)
    p.add_argument("--long", type=int, default=6_000, help="long training conversations")
    p.add_argument("--eval", type=int, default=500, help="conversations per evaluation set")
    args = p.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    fmt, cap = ChatFormat(tok), args.seq_len + 1
    train_stories = stories_from(args.raw / "tsi_train_head.txt")
    val_stories = stories_from(args.raw / "tsi_valid_head.txt")

    train, seen = [], set()
    for d in generate("train", args.conversations, args.long, train_stories):
        if key(d) not in seen:
            seen.add(key(d))
            train.append(d)
    val = {
        "tools": generate("tools", args.eval, 0, val_stories),
        "heldout": generate("heldout", args.eval, 0, val_stories),
        "long": generate("long", 0, args.eval // 2, val_stories),
        "long_heldout": generate("long_heldout", 0, args.eval // 2, val_stories),
    }
    val = {name: [d for d in ds if key(d) not in seen] for name, ds in val.items()}

    def render(ds: list[Dialogue]) -> list[Rendered]:
        return [fmt.render(d.messages) for d in ds]

    args.out.mkdir(parents=True, exist_ok=True)
    rendered = render(train)
    packed = pack(rendered, cap, tok.pad_id)
    meta = {"vocab_size": tok.vocab_size, "seq_len": args.seq_len, "val_sets": list(val)}
    meta["train"] = write_split(args.out, "train", packed, tok)
    meta["bytes_per_token"] = meta["train"]["bytes_per_token"]
    dropped = set(packed.dropped)
    lengths = sorted(len(r.ids) for i, r in enumerate(rendered) if i not in dropped)
    meta["lengths"] = {
        "median": lengths[len(lengths) // 2],
        "over_1024": sum(n > 1024 for n in lengths),
        "over_2048": sum(n > 2048 for n in lengths),
        "longest": lengths[-1],
    }
    for name, ds in val.items():
        meta[f"val_{name}"] = write_split(
            args.out, f"val_{name}", pack(render(ds), cap, tok.pad_id), tok
        )
        with open(args.out / f"eval_{name}.jsonl", "w", encoding="utf-8") as f:
            for d in ds:
                msgs = [
                    {"role": m.role, "content": m.content, "is_call": m.is_call} for m in d.messages
                ]
                f.write(json.dumps({"messages": msgs, "meta": d.meta}, ensure_ascii=False) + "\n")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copyfile(args.tokenizer, args.out / "tokenizer.json")

    t = meta["train"]
    print(
        f"train: {t['conversations']:,} conversations in {t['rows']:,} rows of {cap}, "
        f"{t['real_tokens']:,} tokens ({100 * t['fill']:.1f}% full), {t['tokens']:,} trained, "
        f"{t['dropped']} too long\n  lengths: {meta['lengths']}"
    )
    for name in val:
        v = meta[f"val_{name}"]
        print(f"val_{name}: {v['conversations']} conversations, {v['dropped']} dropped")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
