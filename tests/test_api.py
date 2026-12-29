"""The OpenAI-style API: request -> model format, model tokens -> response, and the HTTP server.

The model is replaced by a writer that returns prepared tokens, so no weights are needed."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch

from tinygpt.api.openai import complete, fit, to_messages, to_response
from tinygpt.config import ModelConfig
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.tokenizer import BPETokenizer
from tinygpt.tokenizer.bpe import SPECIAL_TOKENS

spec = importlib.util.spec_from_file_location(
    "serve_api", Path(__file__).parents[1] / "scripts" / "serve_api.py"
)
serve_api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve_api)

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather of a city.",
    "parameters": {"type": "object", "required": ["city"], "properties": {
        "city": {"type": "string"}, "unit": {"enum": ["c", "f"], "type": "string"}}}}}  # fmt: skip


@pytest.fixture(scope="module")
def fmt() -> ChatFormat:
    text = [f'the weather in town {i} is {i * 7} degrees, {{"city": "x{i}"}}' for i in range(200)]
    return ChatFormat(BPETokenizer.train(text, vocab_size=300, special_tokens=SPECIAL_TOKENS))


def writer_of(fmt: ChatFormat, message: Message, seen: list | None = None):
    after = [Message.result("{}")] if message.is_call else []
    ids = list(fmt.render([Message.user("x"), message, *after]).turns()[0][1])

    def write(prompt, max_new, temperature):
        if seen is not None:
            seen.append((prompt, max_new, temperature))
        yield from ids[:max_new]

    return write


def ask(fmt: ChatFormat, request: dict, message: Message) -> dict:
    return to_response(list(complete(request, fmt, writer_of(fmt, message), 512, "m")))


USER = {"role": "user", "content": "Weather in Oslo?"}


def test_request_to_messages() -> None:
    history = [
        {"role": "system", "content": "Be brief."},
        USER,
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function",
             "function": {"name": "get_weather", "arguments": '{"city": "Oslo"}'}},
            {"id": "b", "type": "function",
             "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]},
        {"role": "tool", "tool_call_id": "b", "content": "hot"},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "cold"}]},
    ]  # fmt: skip
    out = to_messages({"messages": history, "tools": [WEATHER]})
    assert [m.role for m in out] == [
        "system", "tools", "user", "assistant", "tool", "assistant", "tool"]  # fmt: skip
    assert [out[4].content, out[6].content] == ["cold", "hot"]  # matched by id, not by order
    tools = json.loads(out[1].content)
    assert tools[0]["required"] == ["city"]
    assert tools[0]["parameters"]["unit"]["enum"] == ["c", "f"]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [USER, {"role": "assistant", "content": "hi"}],
        [USER, {"role": "robot", "content": "hi"}],
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
    ],
)
def test_bad_requests_are_rejected(messages: list) -> None:
    with pytest.raises(ValueError):
        to_messages({"messages": messages})


def test_text_and_tool_call_responses(fmt: ChatFormat) -> None:
    said = ask(fmt, {"messages": [USER]}, Message.assistant("It is 7 degrees — brr."))
    choice = said["choices"][0]
    assert choice["message"]["content"] == "It is 7 degrees — brr."
    assert choice["finish_reason"] == "stop" and "tool_calls" not in choice["message"]
    usage = said["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    call = Message.call("get_weather", {"city": "Oslo"})
    called = ask(fmt, {"messages": [USER], "tools": [WEATHER]}, call)["choices"][0]
    assert called["finish_reason"] == "tool_calls" and called["message"]["content"] is None
    f = called["message"]["tool_calls"][0]["function"]
    assert f["name"] == "get_weather" and json.loads(f["arguments"]) == {"city": "Oslo"}


def test_length_limit_and_defaults(fmt: ChatFormat) -> None:
    seen: list = []
    long = Message.assistant("very long answer about the weather in town " * 4)
    request = {"messages": [USER], "max_tokens": 3}
    out = to_response(list(complete(request, fmt, writer_of(fmt, long, seen), 512, "m")))
    assert out["choices"][0]["finish_reason"] == "length"
    assert seen[0][1:] == (3, 0.7)


def test_history_is_cut_from_the_oldest_exchange(fmt: ChatFormat) -> None:
    head = [Message.system("Be brief."), Message.tools("[]")]
    old = [Message.user("old question " * 20), Message.assistant("old answer")]
    new = [Message.user("new question")]
    room = len(fmt.prompt([*head, *new])) + 3
    assert fit(fmt, [*head, *old, *new], room) == fmt.prompt([*head, *new])
    with pytest.raises(ValueError):
        fit(fmt, [*head, *new], 5)


def test_model_writer_stops_and_is_greedy() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=320, seq_len=64, n_layer=1, n_head=2, d_model=32)
    model = GPT(cfg).eval()
    write = serve_api.model_writer(model, tool_call_id=-1, end_id=-1, top_k=0)
    a, b = list(write([1, 2, 3], 5, 0.0)), list(write([1, 2, 3], 5, 0.0))
    assert a == b and len(a) == 5
    stop = serve_api.model_writer(model, tool_call_id=-1, end_id=a[0], top_k=0)
    assert list(stop([1, 2, 3], 5, 0.0)) == a[:1]


@pytest.fixture
def url(fmt: ChatFormat):
    handler = serve_api.make_handler(fmt, writer_of(fmt, Message.assistant("Fine.")), 512)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def post(url: str, body: dict) -> str:
    req = urllib.request.Request(
        f"{url}/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode()


def test_http_plain_stream_and_error(url: str) -> None:
    plain = json.loads(post(url, {"messages": [USER]}))
    assert plain["choices"][0]["message"]["content"] == "Fine."

    body = {"messages": [USER], "stream": True, "stream_options": {"include_usage": True}}
    events = [e.removeprefix("data: ") for e in post(url, body).split("\n\n") if e]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text == "Fine."
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] > 0

    with pytest.raises(urllib.error.HTTPError) as e:
        post(url, {"messages": []})
    assert e.value.code == 400
    with urllib.request.urlopen(f"{url}/models", timeout=20) as r:
        assert json.loads(r.read())["data"][0]["id"] == "tiny-gpt-v2"
