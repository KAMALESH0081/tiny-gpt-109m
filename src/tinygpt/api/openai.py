"""The OpenAI ``/v1/chat/completions`` protocol on top of the v2 chat format (PLAN.md phase 7).

Request messages become ``Message``s, OpenAI function tools become the compact definitions the model
was trained on, and the model's turn becomes text or ``tool_calls``. The model itself is a
``Writer``: given prompt ids it yields new ids, so all of this is testable without weights.

History that does not fit in the context loses its oldest exchanges; the system message and the
tool definitions are always kept (no summarizing).
"""

from __future__ import annotations

import codecs
import json
import time
import uuid
from collections.abc import Callable, Iterator

from tinygpt.agent.tools import parse_call
from tinygpt.posttrain.chat import ChatFormat, Message, check_messages, tools_text

# (prompt ids, max new tokens, temperature) -> new ids, one at a time
Writer = Callable[[list[int], int, float], Iterator[int]]
DEFAULT_MAX_TOKENS = 512


def _text(content: object) -> str:
    """OpenAI allows a string, null, or a list of {"type": "text", "text": ...} parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(p.get("type") == "text" for p in content):
        return "".join(p["text"] for p in content)
    raise ValueError("only text content is supported")


def compact_tool(tool: dict) -> dict:
    """OpenAI ``{"type": "function", "function": {...JSON schema}}`` -> the trained form."""
    f = tool["function"]
    schema = f.get("parameters") or {}
    props = {}
    for key, p in (schema.get("properties") or {}).items():
        kind = p.get("type") or next(
            (o["type"] for o in p.get("anyOf", []) if o.get("type") != "null"), "string"
        )
        props[key] = {"type": kind, "description": p.get("description") or key.replace("_", " ")}
        if "enum" in p:
            props[key]["enum"] = p["enum"]
    return {"name": f["name"], "description": f.get("description", ""), "parameters": props,
            "required": list(schema.get("required") or [])}  # fmt: skip


def to_messages(request: dict) -> list[Message]:
    """The request's conversation in the model's format. Parallel tool calls of one assistant
    message become call, result, call, result, matched by ``tool_call_id``."""
    system = [
        _text(m["content"]) for m in request["messages"] if m["role"] in ("system", "developer")
    ]
    out = [Message.system("\n".join(system))] if system else []
    tools = request.get("tools") or []
    if tools and request.get("tool_choice") != "none":
        out.append(Message.tools(tools_text([compact_tool(t) for t in tools])))
    results = {
        m["tool_call_id"]: _text(m["content"]) for m in request["messages"] if m["role"] == "tool"
    }
    for m in request["messages"]:
        role = m["role"]
        if role == "user":
            out.append(Message.user(_text(m["content"])))
        elif role == "assistant":
            text = _text(m.get("content"))
            if text:
                out.append(Message.assistant(text))
            for call in m.get("tool_calls") or []:
                if call["id"] not in results:
                    raise ValueError(f"tool call {call['id']} has no tool message with its result")
                f = call["function"]
                out.append(Message.call(f["name"], json.loads(f["arguments"] or "{}")))
                out.append(Message.result(results[call["id"]]))
        elif role not in ("system", "developer", "tool"):
            raise ValueError(f"unknown role {role!r}")
    if not out or out[-1].role not in ("user", "tool"):
        raise ValueError("the last message must be from the user or a tool")
    check_messages(out)
    return out


def fit(fmt: ChatFormat, messages: list[Message], room: int) -> list[int]:
    """The prompt ids, dropping the oldest exchanges until they are at most ``room`` long."""
    head = [m for m in messages if m.role in ("system", "tools")]
    body = messages[len(head) :]
    while True:
        ids = fmt.prompt([*head, *body])
        if len(ids) <= room:
            return ids
        later = next((i for i in range(1, len(body)) if body[i].role == "user"), None)
        if later is None:
            raise ValueError(f"the last exchange needs {len(ids)} tokens; only {room} fit")
        body = body[later:]


def complete(
    request: dict, fmt: ChatFormat, writer: Writer, seq_len: int, model_name: str
) -> Iterator[dict]:
    """Yields ``chat.completion.chunk`` objects; the last one carries finish_reason and usage.
    ``to_response`` folds them into one ``chat.completion``."""
    max_new = request.get("max_completion_tokens") or request.get("max_tokens")
    max_new = min(max_new or DEFAULT_MAX_TOKENS, seq_len // 2)
    temperature = request.get("temperature")
    temperature = 0.7 if temperature is None else float(temperature)
    prompt = fit(fmt, to_messages(request), seq_len - max_new)
    base = {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_name}  # fmt: skip

    def chunk(delta: dict, finish: str | None = None, **extra) -> dict:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}

    yield chunk({"role": "assistant", "content": ""})
    utf8 = codecs.getincrementaldecoder("utf-8")("replace")
    call_ids: list[int] | None = None
    written, finish = 0, "length"
    for token in writer(prompt, max_new, temperature):
        written += 1
        if token == fmt.end:
            finish = "stop"
            break
        if written == 1 and token == fmt.tool_call:
            call_ids = []  # a call is sent whole, once it can be parsed
        elif call_ids is not None:
            call_ids.append(token)
        # other special ids are never shown; a chunk may wait for the rest of a UTF-8 character
        elif token < len(fmt.tok.vocab) and (text := utf8.decode(fmt.tok.decode_bytes([token]))):
            yield chunk({"content": text})
    if call_ids is not None:
        raw = fmt.tok.decode([i for i in call_ids if i < len(fmt.tok.vocab)])
        call = parse_call(raw)
        if call is None:  # not valid JSON: hand the text back rather than inventing a call
            yield chunk({"content": raw})
        else:
            finish = "tool_calls"
            yield chunk({"tool_calls": [{
                "index": 0, "id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }]})  # fmt: skip
    usage = {"prompt_tokens": len(prompt), "completion_tokens": written,
             "total_tokens": len(prompt) + written}  # fmt: skip
    yield chunk({}, finish, usage=usage)


def to_response(chunks: list[dict]) -> dict:
    """One ``chat.completion`` from the chunks of ``complete``."""
    deltas = [c["choices"][0]["delta"] for c in chunks]
    calls = [{k: v for k, v in t.items() if k != "index"}
             for d in deltas for t in d.get("tool_calls", [])]  # fmt: skip
    content = "".join(d.get("content") or "" for d in deltas)
    message = {"role": "assistant", "content": content or (None if calls else "")}
    if calls:
        message["tool_calls"] = calls
    last = chunks[-1]
    return {
        "id": last["id"], "object": "chat.completion", "created": last["created"],
        "model": last["model"], "usage": last["usage"],
        "choices": [{"index": 0, "message": message,
                     "finish_reason": last["choices"][0]["finish_reason"]}],
    }  # fmt: skip
