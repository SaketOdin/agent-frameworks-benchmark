"""A fake Anthropic Messages API at the HTTP layer.

Plugged into a framework's *real* Claude connector through an ``httpx``
``MockTransport``, it answers with scripted Messages-API JSON (thinking block +
tool_use blocks) and records every request body and header. That lets offline
tests check what each connector really sends (sampling params, thinking, effort,
fallbacks, cache breakpoints) and whether it replays thinking blocks unchanged.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from typing import Any

from afb_core.cases import ScriptedTurn
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS

SAMPLING = ("temperature", "top_p", "top_k")


def http_module() -> Any:
    """The HTTP library the installed anthropic SDK uses: ``httpx2`` from anthropic 2.x, ``httpx`` before."""
    try:
        return importlib.import_module("httpx2")
    except ImportError:
        return importlib.import_module("httpx")


class MockAnthropic:
    def __init__(self, script: Sequence[ScriptedTurn]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def _message(self, n: int, model: str) -> dict[str, Any]:
        turn = self.script[n] if n < len(self.script) else ScriptedTurn(text="Done.")
        content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "", "signature": f"sig-{n}"}]
        if turn.text:
            content.append({"type": "text", "text": turn.text})
        content += [{"type": "tool_use", "id": f"toolu_{n:02d}_{i}", "name": c.name, "input": dict(c.args)}
                    for i, c in enumerate(turn.calls)]
        return {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": model, "content": content,
                "stop_reason": "tool_use" if turn.calls else "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": SCRIPTED_INPUT_TOKENS, "output_tokens": SCRIPTED_OUTPUT_TOKENS,
                          "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}

    def handler(self, request: Any) -> Any:
        http = http_module()
        body = json.loads(request.content)
        self.requests.append({"path": request.url.path, "query": str(request.url.params),
                              "headers": dict(request.headers), "body": body})
        if request.url.path.endswith("/count_tokens"):
            return http.Response(200, json={"input_tokens": SCRIPTED_INPUT_TOKENS})
        n = sum(1 for m in body["messages"] if m["role"] == "assistant")
        msg = self._message(n, body["model"])
        if body.get("stream"):
            return http.Response(200, content=_sse(msg), headers={"content-type": "text/event-stream"})
        return http.Response(200, json=msg)

    def client(self) -> Any:
        """An HTTP client (of the SDK's own HTTP library) that talks to this fake."""
        http = http_module()
        return http.Client(transport=http.MockTransport(self.handler))

    def async_client(self) -> Any:
        http = http_module()

        async def handle(request: Any) -> Any:
            await request.aread()
            return self.handler(request)

        return http.AsyncClient(transport=http.MockTransport(handle))

    # ------------------------------------------------------------ assertions

    @property
    def count_tokens_calls(self) -> int:
        return sum(r["path"].endswith("/count_tokens") for r in self.requests)

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [r["body"] for r in self.requests if not r["path"].endswith("/count_tokens")]

    def sent_sampling_params(self) -> list[str]:
        return sorted({k for b in self.bodies for k in SAMPLING if k in b})

    def replayed_thinking(self) -> bool:
        """Did every later request carry the earlier turns' thinking blocks back unchanged?"""
        for b in self.bodies[1:]:
            for m in b["messages"]:
                if m["role"] != "assistant":
                    continue
                if not isinstance(m["content"], list):
                    return False
                if not any(blk.get("type") == "thinking" and str(blk.get("signature", "")).startswith("sig-")
                           for blk in m["content"]):
                    return False
        return len(self.bodies) > 1


def _sse(msg: dict[str, Any]) -> bytes:
    """The same message as a Messages-API event stream."""
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": {**msg, "content": [], "stop_reason": None,
                                                                 "usage": {**msg["usage"], "output_tokens": 0}}})]
    for i, block in enumerate(msg["content"]):
        if block["type"] == "thinking":
            start, delta = {"type": "thinking", "thinking": ""}, {"type": "signature_delta",
                                                                   "signature": block["signature"]}
        elif block["type"] == "text":
            start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": start}),
                   ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": delta}),
                   ("content_block_stop", {"type": "content_block_stop", "index": i})]
    events += [("message_delta", {"type": "message_delta",
                                  "delta": {"stop_reason": msg["stop_reason"], "stop_sequence": None},
                                  "usage": {"output_tokens": msg["usage"]["output_tokens"]}}),
               ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()
