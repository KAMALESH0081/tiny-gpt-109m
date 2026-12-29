"""v2 tool dialogues: well formed, copyable, and held-out ones really unseen."""

import json

import pytest

from tinygpt.agent.tools import parse_call
from tinygpt.posttrain.chat import ChatFormat, Message, check_messages
from tinygpt.posttrain.toolbank import HELD, TRAIN
from tinygpt.posttrain.toolgen import Gen, check
from tinygpt.tokenizer import BPETokenizer

STORY = [Message.user("Tell me a story."), Message.assistant("Once there was a cat.")]


def dialogues(n=1500, **kw):
    gen = Gen(kw.pop("seed", 0), stories=[STORY], **kw)
    return [gen.conversation() for _ in range(n)] + [
        gen.long_conversation(1500) for _ in range(n // 10)
    ]


@pytest.fixture(scope="module", params=[False, True], ids=["train", "heldout"])
def sample(request):
    return dialogues(heldout=request.param)


def test_well_formed_and_calls_match_their_definitions(sample):
    for d in sample:
        check_messages(d.messages)
        assert check(d) is None, check(d)


def test_string_arguments_can_be_copied_from_the_conversation(sample):
    """The model can only copy what it has read: every string argument appears earlier, as it is or
    as a date written out."""
    months = "January February March April May June July August September October November December"
    for d in sample:
        seen = ""
        for m in d.messages:
            if m.is_call:
                for v in parse_call(m.content).arguments.values():
                    if not isinstance(v, str) or v in seen:
                        continue
                    y, mo, day = v.split("-")  # only a date may be written differently
                    assert f"{months.split()[int(mo) - 1]} {int(day)}, {y}" in seen, (v, seen)
            if m.role != "tools":
                seen += m.content + "\n"


def test_covers_every_kind_of_exchange():
    kinds = {k for d in dialogues() for k in d.meta["kinds"]}
    assert kinds >= {"call", "again", "missing", "error", "unsupported", "about", "talk",
                     "remember", "recall", "passage", "json", "story", "chain",
                     "late_fact", "late_result", "late_tool"}  # fmt: skip


def test_heldout_shares_no_names_descriptions_or_wordings():
    def seen(ds):
        specs = [s for d in ds for s in d.meta["tools"]]
        return (
            {s["name"] for s in specs},
            {s["description"] for s in specs},
            {p for s in specs for p in s["parameters"]},
        )

    for a, b in zip(seen(dialogues()), seen(dialogues(heldout=True)), strict=True):
        assert a and b and not a & b
    assert not set(TRAIN.things) & set(HELD.things)
    assert not set(TRAIN.says) & set(HELD.says)
    assert not set(TRAIN.frames) & set(HELD.frames)
    names = lambda bank: {n for p in bank.params.values() for n in p.names}  # noqa: E731
    assert not names(TRAIN) & names(HELD)


def test_same_seed_same_data():
    a, b = dialogues(50, seed=7), dialogues(50, seed=7)
    assert [d.messages for d in a] == [d.messages for d in b]


def test_long_conversations_are_long():
    gen = Gen(3, stories=[STORY])
    for _ in range(20):
        chars = sum(len(m.content) for m in gen.long_conversation(3000).messages)
        assert chars > 6500  # target 3,000 tokens


def test_tools_turn_renders_and_is_not_trained_on():
    d = next(d for d in dialogues(30) if d.meta["tools"])
    text = [m.content for m in d.messages]
    tok = BPETokenizer.train(text * 3, vocab_size=400)
    fmt = ChatFormat(tok)
    rendered = fmt.render(d.messages)
    at = rendered.ids.index(tok.token_id("<|tools|>"))
    end = rendered.ids.index(fmt.end, at)
    assert rendered.mask[at : end + 1] == [0] * (end + 1 - at)
    assert json.loads(tok.decode(rendered.ids[at + 1 : end])) == d.meta["tools"]
