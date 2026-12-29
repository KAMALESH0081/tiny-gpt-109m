"""v2 accuracy on frozen conversations (scripts/prepare_sft_v2.py), every assistant turn a test.

The model sees the gold conversation up to the turn and writes it greedily.

  call   did it call a tool, a declared one, with exactly the gold arguments (and the right types)?
  text   did it refrain from calling, and copy every value with a digit (ids, dates, numbers) that
         the gold answer takes from earlier in the conversation?

The end of a long conversation needs something from its start (a fact, a result field, or the same
tool call again). That turn is also reported by the length of the history before it, the
long-context check of PLAN.md; for a fact or a result field the asked value itself must appear.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from tinygpt.agent.tools import parse_call
from tinygpt.eval.tool_eval import Case, exact_turns, write_turn
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.posttrain.toolgen import Dialogue, check

_VALUE = re.compile(r"[A-Za-z0-9.:_@/-]*\d[A-Za-z0-9.:_@/-]*")
BUCKETS = (1024, 2048, 3072, 4096)


def load_dialogues(path: str | Path) -> list[Dialogue]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
    return [Dialogue([Message(**m) for m in r["messages"]], r["meta"]) for r in rows]


def copied_values(d: Dialogue, i: int) -> set[str]:
    """Values with a digit in gold turn ``i`` that the model could copy from before it."""
    seen = "\n".join(m.content for m in d.messages[:i])
    found = (v.rstrip(".:") for v in _VALUE.findall(d.messages[i].content))
    return {v for v in found if v in seen}


def late_turn(d: Dialogue) -> int | None:
    """The message index of the turn that needs the start of a long conversation."""
    kind = d.meta["kinds"][-1]
    if not kind.startswith("late_"):
        return None
    at = [i for i, m in enumerate(d.messages) if m.role == "assistant"]
    return at[-2] if kind == "late_tool" else at[-1]  # late_tool: the call, not its report


def asked_value(answer: str) -> str:
    """ "Your passport number is X." / "The fare was X." -> "X"."""
    return re.split(r" is | was ", answer, maxsplit=1)[-1].rstrip(".")


def score(fmt: ChatFormat, d: Dialogue, i: int, written: list[int]) -> dict[str, bool]:
    gold, turn = d.messages[i], fmt.parse_turn(written)
    called = turn.kind == "call"
    s = {"decision": called == gold.is_call}
    if gold.is_call:
        call = parse_call(turn.text) if called and turn.finished else None
        probe = Dialogue([Message("assistant", turn.text, is_call=True)], d.meta)
        s["valid"] = call is not None and check(probe) is None
        s["name"] = call is not None and call.name == parse_call(gold.content).name
        s["args"] = call == parse_call(gold.content)
        s["correct"] = s["args"]
    else:
        needed = {asked_value(gold.content)} if i == late_turn(d) else copied_values(d, i)
        s["correct"] = turn.finished and not called and all(v in turn.text for v in needed)
    return s


@torch.no_grad()
def evaluate(model: GPT, fmt: ChatFormat, dialogues: list[Dialogue], device) -> dict:
    rendered = [fmt.render(d.messages) for d in dialogues]
    keep = [k for k, r in enumerate(rendered) if len(r.ids) <= model.cfg.seq_len]
    dialogues, rendered = [dialogues[k] for k in keep], [rendered[k] for k in keep]
    exact = exact_turns(model, rendered, device, batch_size=4)
    rows = []
    for d, r, flags in zip(dialogues, rendered, exact, strict=True):
        at = [i for i, m in enumerate(d.messages) if m.role == "assistant"]
        for i, (prefix, gold), ok in zip(at, r.turns(), flags, strict=True):
            case = Case(prefix, gold, "", None, None, {})
            written = gold if ok else write_turn(model, fmt, case, device)
            rows.append({**score(fmt, d, i, written), "call": d.messages[i].is_call,
                         "late": i == late_turn(d), "history": len(prefix)})  # fmt: skip

    def mean(group: list[dict], key: str) -> dict:
        return {"n": len(group), key: sum(r[key] for r in group) / len(group) if group else None}

    calls = [r for r in rows if r["call"]]
    report = {
        "conversations": len(dialogues),
        "call": {k: mean(calls, k)[k] for k in ("decision", "valid", "name", "args")}
        if calls else {},
        "calls": len(calls),
        "text": mean([r for r in rows if not r["call"]], "correct"),
    }  # fmt: skip
    late = [r for r in rows if r["late"]]
    if late:
        report["late"] = {
            f"<={hi}": mean([r for r in late if lo < r["history"] <= hi], "correct")
            for lo, hi in zip((0, *BUCKETS), BUCKETS, strict=False)
        }
    return report
