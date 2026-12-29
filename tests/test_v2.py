"""v2: the two configs, 4,096-token attention and the context switch inside one run."""

import csv
from dataclasses import replace
from pathlib import Path

import torch

from test_training import tiny_config
from tinygpt.config import load_config
from tinygpt.data.shards import build_shards
from tinygpt.model import GPT
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint
from tinygpt.training.logger import MetricsLogger
from tinygpt.training.trainer import train

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_v2_stages_share_one_schedule():
    short = load_config(CONFIGS / "v2.yaml")
    long = load_config(CONFIGS / "v2_long.yaml")
    assert short.model.num_params_estimate() == long.model.num_params_estimate()
    assert round(short.model.num_params_estimate() / 1e5) == 1089  # 108.9M
    assert short.tokens_per_step == long.tokens_per_step == 131_072
    assert short.optim == long.optim
    assert short.train.max_steps == long.train.max_steps
    assert short.train.run_name == long.train.run_name  # stage 2 resumes stage 1's checkpoint
    assert 0 < short.train.stop_step < short.train.max_steps and long.train.stop_step == 0


def test_attention_at_4096_matches_reference_and_kv_cache():
    cfg = load_config(
        CONFIGS / "debug_cpu.yaml", ["model.seq_len=4096", "model.rope_theta=40000"]
    ).model
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 4096))
    with torch.no_grad():
        manual, _ = model(x)
        model.cfg.attn_impl = "sdpa"
        sdpa, _ = model(x)
        cache = model.new_cache(1)
        model(x[:, :4090], cache=cache)
        for i in range(4090, 4096):
            step, _ = model(x[:, i : i + 1], cache=cache)
    torch.testing.assert_close(sdpa, manual, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(step[:, -1], sdpa[:, -1], atol=1e-4, rtol=1e-4)


def test_context_switch_inside_one_run(tmp_path, tiny_shards):
    """Stop at stop_step, resume with a longer context: same schedule, finishes at max_steps."""
    cfg = tiny_config(tmp_path, max_steps=6, stop_step=4)
    out = train(cfg, data_dir=tiny_shards, log=False)
    assert out["step"] == 4 and not out["finished"]
    assert train(cfg, data_dir=tiny_shards, log=False)["step"] == 4  # a re-run must not go past it

    long = replace(
        cfg,
        model=replace(cfg.model, seq_len=cfg.model.seq_len * 4, rope_theta=40_000.0),
        train=replace(cfg.train, stop_step=0),
    )
    out = train(long, data_dir=tiny_shards, log=False)
    assert out["step"] == 6 and out["finished"]
    assert load_checkpoint(Path(cfg.train.out_dir) / cfg.train.run_name / "last.pt")["final"]


def test_metrics_csv_keeps_columns_when_validation_sets_change(tmp_path):
    for name, step in (("val_bpb_stories", 1), ("val_bpb_books", 2)):
        logger = MetricsLogger(tmp_path, tensorboard=False, extra_fields=[name])
        logger.log(step=step, **{name: float(step)})
        logger.close()
    with open(tmp_path / "metrics.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["step"], r["val_bpb_stories"], r["val_bpb_books"]) for r in rows] == [
        ("1", "1.0", ""),
        ("2", "", "2.0"),
    ]


def test_long_documents_survive_a_raised_max_chars(tmp_path):
    from tinygpt.data.clean import FilterConfig, clean_documents

    book = " ".join(f"word{i}" for i in range(20_000))  # over the default 100,000 characters
    book = book.translate(str.maketrans("0123456789", "abcdefghij"))
    assert not list(clean_documents([book]))
    docs = list(clean_documents([book], FilterConfig(max_chars=10_000_000)))
    assert docs == [book]
    tok = BPETokenizer.train(docs, vocab_size=300)
    meta = build_shards(docs, tok, tmp_path, val_permille=0)
    assert meta["train"]["tokens"] > 4096


def test_new_special_tokens_are_reserved():
    text = "the quick brown fox jumps over the lazy dog, again and again and again"
    tok = BPETokenizer.train([text], vocab_size=280)
    assert tok.vocab_size == 280
    ids = tok.encode("<|tools|><|spare_5|>")
    assert ids == [tok.token_id("<|tools|>"), tok.token_id("<|spare_5|>")]


def test_reflow_joins_wrapped_lines_only():
    from tinygpt.data.clean import reflow

    long = "He had pleaded for her in her petition for separation"
    assert reflow(f"      {long}\r\n      from her husband.\r\n\r\nNext.") == (
        f"{long} from her husband.\n\nNext."
    )
    # a blank line after every line: two newlines are the wrap, three end the paragraph
    double = f"{long}\r\n\r\nfrom her husband.\r\n\r\n\r\n\r\nNext.\r\n\r\nLast."
    assert reflow(double) == f"{long} from her husband.\n\nNext.\nLast."
    assert reflow("Roses are red,\nViolets are blue.") == "Roses are red,\nViolets are blue."


def test_one_source_from_several_folders(tmp_path):
    from tinygpt.data.loader import TokenShards
    from tinygpt.data.mix import mix_datasets

    docs = [f"the cat sat on mat number {'i' * n}" for n in range(1, 60)]
    tok = BPETokenizer.train(docs, vocab_size=300)
    a = build_shards(docs[:30], tok, tmp_path / "a", val_permille=300)
    b = build_shards(docs[30:], tok, tmp_path / "b", val_permille=300)
    c = build_shards(docs[:5], tok, tmp_path / "c", val_permille=300)
    meta = mix_datasets({"web": [tmp_path / "a", tmp_path / "b"], "other": tmp_path / "c"},
                        tmp_path / "mix")  # fmt: skip
    web = meta["sources"]["web"]
    assert web["train_tokens"] == a["train"]["tokens"] + b["train"]["tokens"]
    assert web["val_tokens"] == a["val"]["tokens"] + b["val"]["tokens"]
    assert web["num_bytes"] == a["num_bytes"] + b["num_bytes"]
    total = web["train_tokens"] + c["train"]["tokens"]
    assert TokenShards(tmp_path / "mix", "train").total_tokens == total
