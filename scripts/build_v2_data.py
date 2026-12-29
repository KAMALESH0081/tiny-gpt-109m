"""Phase 2: the v2 tokenizer and pre-training shards, one raw file at a time (PLAN.md section 3).

Steps, each skipped if its output already exists, so a stopped run continues where it was:
  1. train the 16k tokenizer on a web + stories + books sample;
  2. download each raw file, clean and tokenize it into <root>/parts/<name>, delete the download;
  3. join the parts into mix_v2 (1,024 stage) and mix_v2_long (4,096 stage).

Only files this script downloaded into <root>/raw are ever deleted; --stories and --web0 (kept
from v1) are read and left alone.

Usage (from the project folder):
    python scripts/build_v2_data.py --root D:/tinygpt_data/v2 \
        --stories D:/tinygpt_data/raw_full/TinyStories-train.txt \
        --web0 D:/tinygpt_data/raw_fineweb/000_00000.parquet
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

from tinygpt.data.clean import CleanStats, FilterConfig, clean_documents, reflow
from tinygpt.data.mix import mix_datasets
from tinygpt.data.shards import build_shards
from tinygpt.data.sources import iter_parquet, iter_txt
from tinygpt.tokenizer import BPETokenizer

HUB = "https://huggingface.co"
WEB_REPO, WEB_DIR = "HuggingFaceFW/fineweb-edu", "sample/10BT"  # ODC-BY
BOOK_REPO, BOOK_DIR = "sedthh/gutenberg_english", "data"  # public-domain books

STORY_REPO, STORY_FILE = "roneneldan/TinyStories", "TinyStories-train.txt"  # CDLA-Sharing-1.0

WEB_FILES = range(1, 7)  # plus --web0: about 5.5B tokens for the 1,024 stage
LONG_FILES = range(7, 9)  # only their long pages, for the 4,096 stage
LONG_MIN_CHARS = 8_000  # about 2,000 tokens
BOOK_FILTER = FilterConfig(min_chars=10_000, max_chars=2_000_000)


def hub_files(repo: str, folder: str) -> list[dict]:
    url = f"{HUB}/api/datasets/{repo}/tree/main/{folder}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return sorted((f for f in json.load(r) if f["type"] == "file"), key=lambda f: f["path"])


def download(repo: str, entry: dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and dest.stat().st_size == entry["size"]):
        print(f"downloading {entry['path']} ({entry['size'] / 1e9:.2f} GB)", flush=True)
        url = f"{HUB}/datasets/{repo}/resolve/main/{entry['path']}"
        subprocess.run(
            ["curl", "-sSL", "--fail", "-C", "-", "--retry", "30", "--retry-delay", "10",
             "--retry-all-errors", "-o", str(dest), url],
            check=True,
        )  # fmt: skip
    if dest.stat().st_size != entry["size"]:
        raise SystemExit(f"{dest}: {dest.stat().st_size:,} bytes, expected {entry['size']:,}")
    return dest


def book_documents(path: Path) -> Iterator[str]:
    for text in iter_parquet(path, "TEXT"):
        if "Project Gutenberg" not in text:  # leftover licence pages (3% of books)
            yield reflow(text)


def build_part(
    out: Path,
    docs: Iterable[str],
    tok: BPETokenizer,
    filters: FilterConfig,
    workers: int,
    batch_docs: int,
    val_permille: int = 5,
) -> None:
    stats = CleanStats()
    t0 = time.perf_counter()
    meta = build_shards(
        clean_documents(docs, filters, stats=stats),
        tok,
        out,
        shard_tokens=50_000_000,
        val_permille=val_permille,
        num_workers=workers,
        batch_docs=batch_docs,
    )
    print(
        f"{out.name}: {stats.report()}\n  train {meta['train']['tokens']:,} val "
        f"{meta['val']['tokens']:,} tokens, {meta['bytes_per_token']:.2f} bytes/token, "
        f"{time.perf_counter() - t0:.0f}s",
        flush=True,
    )


def take(docs: Iterable[str], n_bytes: int) -> Iterator[str]:
    """Documents from ``docs`` until about ``n_bytes`` have been yielded."""
    for d in docs:
        yield d
        n_bytes -= len(d)
        if n_bytes <= 0:
            return


def train_tokenizer(path: Path, stories: Path, web0: Path, books: Path) -> BPETokenizer:
    web = clean_documents(iter_parquet(web0))
    sample = list(take(web, 170_000_000))
    held_web = list(take(web, 10_000_000))  # the pages that follow: not trained on
    story_docs = clean_documents(iter_txt(stories))
    sample += take(story_docs, 20_000_000)
    held_stories = list(take(story_docs, 5_000_000))
    book_docs = clean_documents(book_documents(books), BOOK_FILTER)
    sample += take(book_docs, 12_000_000)
    held_books = list(take(book_docs, 5_000_000))
    t0 = time.perf_counter()
    tok = BPETokenizer.train(sample, vocab_size=16384)
    tok.save(path)
    print(f"tokenizer trained on {len(sample):,} documents in {time.perf_counter() - t0:.0f}s")
    for name, docs in (("web", held_web), ("stories", held_stories), ("books", held_books)):
        text = "\n".join(docs)
        ids = tok.encode(text, allow_special=False)
        assert tok.decode(ids) == text, "round trip failed"
        print(f"  held-out {name}: {len(text.encode()) / len(ids):.3f} bytes/token", flush=True)
    return tok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--root", required=True, type=Path, help="on D:, not C:")
    p.add_argument("--stories", type=Path, help="TinyStories-train.txt; downloaded if not given")
    p.add_argument("--web0", type=Path, help="FineWeb-Edu file 000; downloaded if not given")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    raw, parts = args.root / "raw", args.root / "parts"
    books = hub_files(BOOK_REPO, BOOK_DIR)[0]
    web = {int(Path(f["path"]).name[:3]): f for f in hub_files(WEB_REPO, WEB_DIR)}

    def done(name: str) -> bool:  # build_shards writes meta.json last
        return (parts / name / "meta.json").exists()

    def stories() -> Path:
        if args.stories:
            return args.stories
        entry = next(f for f in hub_files(STORY_REPO, "") if f["path"] == STORY_FILE)
        return download(STORY_REPO, entry, raw / STORY_FILE)

    def web0() -> Path:
        return args.web0 or download(WEB_REPO, web[0], raw / "000.parquet")

    tok_path = args.root / "tokenizer" / "tok16k_v2.json"
    if not tok_path.exists():
        download(BOOK_REPO, books, raw / "books.parquet")
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
    else:
        tok = train_tokenizer(tok_path, stories(), web0(), raw / "books.parquet")

    if not done("books"):
        path = download(BOOK_REPO, books, raw / "books.parquet")
        build_part(parts / "books", book_documents(path), tok, BOOK_FILTER, args.workers, 20, 20)
        path.unlink()
    if not done("tinystories"):
        path = stories()
        docs = iter_txt(path)
        build_part(parts / "tinystories", docs, tok, FilterConfig(), args.workers, 2000)
        if not args.stories:
            path.unlink()
    if not done("web_000"):
        path = web0()
        docs = iter_parquet(path)
        build_part(parts / "web_000", docs, tok, FilterConfig(), args.workers, 2000)
        if not args.web0:
            path.unlink()
    long_filter = FilterConfig(min_chars=LONG_MIN_CHARS)
    for files, prefix, filters in (
        (WEB_FILES, "web", FilterConfig()),
        (LONG_FILES, "long", long_filter),
    ):
        for i in files:
            name = f"{prefix}_{i:03d}"
            if done(name):
                continue
            path = download(WEB_REPO, web[i], raw / f"{i:03d}.parquet")
            build_part(parts / name, iter_parquet(path), tok, filters, args.workers, 500)
            path.unlink()

    mixes = {
        "mix_v2": {
            "tinystories": parts / "tinystories",
            "fineweb_edu": [parts / f"web_{i:03d}" for i in (0, *WEB_FILES)],
        },
        "mix_v2_long": {
            "long_web": [parts / f"long_{i:03d}" for i in LONG_FILES],
            "books": parts / "books",
        },
    }
    for name, sources in mixes.items():
        out = args.root / name
        if not (out / "meta.json").exists():
            shutil.rmtree(out, ignore_errors=True)  # only hard links from an interrupted mix
            mix_datasets(sources, out)
            shutil.copy2(tok_path, out / "tokenizer.json")
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        print(f"{name}: {meta['train']['tokens']:,} train tokens")
        for source, s in meta["sources"].items():
            print(
                f"  {source:12s} train {s['train_tokens']:>13,} val {s['val_tokens']:>11,} "
                f"{s['bytes_per_token']:.3f} bytes/token"
            )
    print("done", flush=True)


if __name__ == "__main__":
    main()
