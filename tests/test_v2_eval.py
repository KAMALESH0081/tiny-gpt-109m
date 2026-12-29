"""The v2 scorer: what counts as a right call, a right answer, and a long-context success."""

from __future__ import annotations

import pytest
import torch

from tinygpt.config import ModelConfig
from tinygpt.eval.v2_eval import asked_value, evaluate, late_turn, score
from tinygpt.model import GPT
from tinygpt.posttrain import v2_rl
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.posttrain.toolgen import Dialogue, Gen
from tinygpt.tokenizer import BPETokenizer
from tinygpt.tokenizer.bpe import SPECIAL_TOKENS

TOOL = {"name": "get_fare", "description": "Get one fare.", "required": ["city", "count"],
        "parameters": {"city": {"type": "string", "description": "city"},
                       "count": {"type": "integer", "description": "count"}}}  # fmt: skip


@pytest.fixture(scope="module")
def fmt() -> ChatFormat:
    text = [f"the fare to town {i} is {i * 37} coins, ask again {i}" for i in range(200)]
    return ChatFormat(BPETokenizer.train(text, vocab_size=300, special_tokens=SPECIAL_TOKENS))


def _dialogue(kind: str = "call") -> Dialogue:
    return Dialogue(
        [
            Message.user("Fare for 3 to Oslo?"),
            Message.call("get_fare", {"city": "Oslo", "count": 3}),
            Message.result('{"fare": "410"}'),
            Message.assistant("The fare is 410."),
        ],
        {"tools": [TOOL], "kinds": [kind], "heldout": False},
    )


def _turn(fmt: ChatFormat, m: Message) -> list[int]:
    after = [Message.result("{}")] if m.is_call else []
    return list(fmt.render([Message.user("x"), m, *after]).turns()[0][1])


def test_call_scores(fmt: ChatFormat) -> None:
    d = _dialogue()
    right = score(fmt, d, 1, _turn(fmt, d.messages[1]))
    assert all(right.values())
    other = Message.call("get_fare", {"city": "Rome", "count": 3})
    s = score(fmt, d, 1, _turn(fmt, other))
    assert s["decision"] and s["valid"] and s["name"] and not s["args"] and not s["correct"]
    wrong_type = Message.call("get_fare", {"city": "Oslo", "count": "3"})
    assert not score(fmt, d, 1, _turn(fmt, wrong_type))["valid"]
    said = score(fmt, d, 1, _turn(fmt, Message.assistant("It is 5.")))
    assert not said["decision"] and not said["correct"]


def test_text_must_copy_values(fmt: ChatFormat) -> None:
    d = _dialogue()
    assert score(fmt, d, 3, _turn(fmt, Message.assistant("It costs 410.")))["correct"]
    assert not score(fmt, d, 3, _turn(fmt, Message.assistant("It costs 401.")))["correct"]
    assert not score(fmt, d, 3, _turn(fmt, d.messages[1]))["correct"]
    unfinished = _turn(fmt, Message.assistant("It costs 410."))[:-1]
    assert not score(fmt, d, 3, unfinished)["correct"]


def test_long_context_turn() -> None:
    assert late_turn(_dialogue()) is None
    assert late_turn(_dialogue("late_tool")) == 1
    assert late_turn(_dialogue("late_fact")) == 3
    assert asked_value("Your home town is New Oslo.") == "New Oslo"
    assert asked_value("The fare was 410.") == "410"
    gen = Gen(0)
    for _ in range(20):
        d = gen.long_conversation(600)
        assert d.messages[late_turn(d)].role == "assistant"


def test_evaluate_runs_on_a_tiny_model(fmt: ChatFormat) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=len(fmt.tok.vocab) + len(SPECIAL_TOKENS), seq_len=256,
                      n_layer=1, n_head=2, d_model=32)  # fmt: skip
    model = GPT(cfg).eval()
    report = evaluate(model, fmt, [_dialogue(), _dialogue("late_fact")], torch.device("cpu"))
    assert report["conversations"] == 2 and report["calls"] == 2
    assert set(report["call"]) == {"decision", "valid", "name", "args"}
    assert report["late"]["<=1024"]["n"] == 1


def test_rl_reward_of_gold_is_one_and_pools_fit(fmt: ChatFormat) -> None:
    # the test tokenizer is nearly one byte per token, so conversations are very long here
    gen = Gen(0)
    short = [c for _ in range(40) for c in v2_rl._cases(fmt, gen.conversation(), False, 10**6)]
    long = [c for _ in range(4)
            for c in v2_rl._cases(fmt, gen.long_conversation(600), True, 10**6)]  # fmt: skip
    assert {c.kind for c in short} == {"call", "reply"} and len(long) == 4
    assert not v2_rl._cases(fmt, gen.long_conversation(600), True, 100)
    for case in [*short, *long]:
        assert v2_rl.reward(fmt, case, list(case.gold)) == 1.0
        assert v2_rl.reward(fmt, case, list(case.gold)[:-1]) == 0.0


def test_rl_reward_does_not_favour_calling(fmt: ChatFormat) -> None:
    d = _dialogue()
    reply = v2_rl._cases(fmt, d, False, 4096)[1]
    assert v2_rl.reward(fmt, reply, _turn(fmt, d.messages[1])) == 0.0
    call = v2_rl._cases(fmt, d, False, 4096)[0]
    other = Message.call("get_fare", {"city": "Rome", "count": 3})
    assert v2_rl.reward(fmt, call, _turn(fmt, other)) == pytest.approx(0.4)
