"""Serve a v2 checkpoint with the OpenAI API, so LangChain can use it.

Usage:
    python scripts/serve_api.py --checkpoint runs/sft_v2/last.pt --tokenizer .../tokenizer.json

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none", model="tiny-gpt-v2")

Standard library only; one request at a time. It listens on localhost and has no login: do not
expose it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from tinygpt.api.openai import Writer, complete, to_response
from tinygpt.config import ModelConfig
from tinygpt.inference.sampling import sample_logits
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint

MAX_BODY = 1 << 22
MODEL_NAME = "tiny-gpt-v2"


def model_writer(model: GPT, tool_call_id: int, end_id: int, top_k: int) -> Writer:
    """Token by token with a KV cache. Tool calls are written greedily whatever the temperature."""

    @torch.no_grad()
    def write(prompt: list[int], max_new: int, temperature: float) -> Iterator[int]:
        cache = model.new_cache(1)
        step = torch.tensor([prompt], device=next(model.parameters()).device)
        for i in range(max_new):
            logits, _ = model(step, cache=cache, last_only=True)
            token = int(sample_logits(logits[:, -1], temperature, top_k))
            if i == 0 and token == tool_call_id:
                temperature = 0.0
            yield token
            if token == end_id:
                return
            step = torch.tensor([[token]], device=step.device)

    return write


def make_handler(fmt: ChatFormat, writer: Writer, seq_len: int):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str) -> None:
            self._json(code, {"error": {"message": message, "type": "invalid_request_error"}})

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                data = [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]
                return self._json(200, {"object": "list", "data": data})
            self._error(404, "not found")

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                return self._error(404, "not found")
            try:
                size = int(self.headers.get("content-length", "0"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("missing or oversized body")
                request = json.loads(self.rfile.read(size))
                with lock:
                    chunks = complete(request, fmt, writer, seq_len, MODEL_NAME)
                    first = next(chunks)  # a bad conversation fails here, before any header
                    if not request.get("stream"):
                        return self._json(200, to_response([first, *chunks]))
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.send_header("cache-control", "no-cache")
                    self.end_headers()  # HTTP/1.0: the body ends when the connection closes
                    usage = (request.get("stream_options") or {}).get("include_usage")
                    for c in [first]:
                        self._event(c, usage)
                    for c in chunks:
                        self._event(c, usage)
                    self.wfile.write(b"data: [DONE]\n\n")
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self._error(400, f"bad request: {e}")
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client went away: generation ends with the loop

        def _event(self, chunk: dict, include_usage: bool) -> None:
            usage = chunk.pop("usage", None)
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            if usage and include_usage:  # OpenAI sends it in its own chunk with no choices
                tail = {**chunk, "choices": [], "usage": usage}
                self.wfile.write(f"data: {json.dumps(tail)}\n\n".encode())
            self.wfile.flush()

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--top-k", type=int, default=40)
    args = p.parse_args()

    ck = load_checkpoint(args.checkpoint)
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    del ck
    model.to(torch.device(args.device)).eval()
    fmt = ChatFormat(BPETokenizer.load(args.tokenizer))
    writer = model_writer(model, fmt.tool_call, fmt.end, args.top_k)
    handler = make_handler(fmt, writer, model.cfg.seq_len)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"serving {MODEL_NAME} on http://127.0.0.1:{args.port}/v1", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
