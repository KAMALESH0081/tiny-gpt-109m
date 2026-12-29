"""GRPO prompts and rewards for v2 (PLAN.md phase 6): the checks of ``eval.v2_eval``, summed.

  call turn   0 if it does not call or never finishes; otherwise 0.2 valid call + 0.2 right tool
              + 0.6 exactly the gold arguments
  text turn   1 if it finishes, does not call and copies the values it has to; otherwise 0

So a plain reply is rewarded as well as a call, and the model cannot win by always calling.
There are two pools: every turn of ordinary conversations, and the one turn of a long conversation
that needs its start.
"""

from __future__ import annotations

import random

from tinygpt.agent.tools import parse_call
from tinygpt.eval.tool_eval import Case
from tinygpt.eval.v2_eval import late_turn, score
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.posttrain.toolgen import Dialogue, Gen

SEEDS = (6, 7)  # scripts/prepare_sft_v2.py uses 1 (training) and 2 to 5 (evaluation)


def _cases(fmt: ChatFormat, d: Dialogue, long: bool, seq_len: int) -> list[Case]:
    r = fmt.render(d.messages)
    if len(r.ids) > seq_len:
        return []
    at = [i for i, m in enumerate(d.messages) if m.role == "assistant"]
    out = []
    for i, (prefix, gold) in zip(at, r.turns(), strict=True):
        if long and i != late_turn(d):
            continue
        m = d.messages[i]
        call = parse_call(m.content) if m.is_call else None
        meta = {"dialogue": d, "mixed": long}  # "mixed" names the pool in train_grpo's log
        out.append(Case(prefix, gold, "call" if m.is_call else "reply", call, None, meta, i))
    return out


def pools(
    fmt: ChatFormat,
    stories: list[list[Message]],
    seq_len: int,
    n: int = 3000,
    n_long: int = 600,
) -> tuple[list[Case], list[Case]]:
    short, long = Gen(SEEDS[0], stories=stories), Gen(SEEDS[1], stories=stories)
    lengths = random.Random(SEEDS[1])
    high = max(seq_len * 7 // 8, 600)
    a = [c for _ in range(n) for c in _cases(fmt, short.conversation(), False, seq_len)]
    b = [
        c
        for _ in range(n_long)
        for c in _cases(
            fmt, long.long_conversation(lengths.randint(high // 3, high)), True, seq_len
        )
    ]
    return a, b


def reward(fmt: ChatFormat, case: Case, written: list[int]) -> float:
    turn = fmt.parse_turn(written)
    if not turn.finished:
        return 0.0
    s = score(fmt, case.meta["dialogue"], case.index, written)
    if case.kind == "call":
        if not s["decision"]:
            return 0.0
        return 0.2 * s["valid"] + 0.2 * s["name"] + 0.6 * s["args"]
    return float(s["correct"] and bool(turn.text.strip()))
