# v2 decisions

v1's decisions (D-001 to D-026) still apply where nothing here says otherwise. They are cited in code comments and live in
[v1's DECISIONS.md](https://github.com/KAMALESH0081/tiny-gpt/blob/main/docs/DECISIONS.md).

## V2-001: warmup 200 steps, first stop check at 131M tokens (2026-12-29)
The first plan had 1,000 warmup steps, which is 131M tokens at 131,072 tokens per step. The stop rule compares against v1
at 65M and 131M tokens, so a healthy run would still have been warming up at both. Warmup is now 200 steps (26M tokens),
65M is information only and the run is judged at 131M.

## V2-002: the 4,096 stage is the same run with another config (2026-12-29)
`configs/v2.yaml` stops at step 42,000 (`train.stop_step`); `configs/v2_long.yaml` resumes the same checkpoint with
`seq_len: 4096` and micro-batch 4. A step stays 131,072 tokens, so the step count, token count and learning-rate schedule
carry on unchanged. `stop_step` is separate from `max_steps` because `max_steps` shapes the schedule.

The long stage is 3,800 steps (498M tokens). The decay starts at step 36,640, so all of the long stage runs inside it: the
square-root decay puts its learning rate at 23% of peak when it starts, falling to 0.

## V2-003: RoPE base 40,000 in the long stage (2026-12-29, not measured)
v1 and stage 1 use 10,000. NTK-aware scaling for 4x the context gives 10,000 x 4^(64/62), about 42,000. Larger bases (500,000)
are used for much longer contexts. There is no sweep, so this is a judgement. SFT and inference must use the same value.

## V2-004: long documents come from data preparation, not a new loader (2026-12-29)
The loader already draws windows of any length from the token stream. What the long stage needs is shards built only from
long documents: `scripts/prepare_data.py --min-chars` (long web pages) and the new `--max-chars` (whole books, which the
default 100,000-character limit would drop). Thresholds are set in phase 2.

## V2-005: no change to the attention code (2026-12-29)
At 4,096 the SDPA path matches the reference attention and KV-cache decoding (`tests/test_v2.py`, tiny model, CPU). Memory
and speed on a T4 are unknown until the pre-flight. If memory is short, the options that already exist are a smaller
micro-batch, `model.ce_chunk_tokens` (v1: saved 2.7 GB, 13% slower) and `model.checkpoint_blocks`.
