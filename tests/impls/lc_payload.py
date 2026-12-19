"""Offline check of what langchain-anthropic would actually send to the API."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from afb_core.approval import ScriptedApprover
from afb_core.port import AgentConfig
from afb_core.schema import Ticket
from afb_core.tools import ToolGateway
from afb_impls._langchain_common import chat_anthropic, lc_tools, system_message


def real_payload(monkeypatch: Any) -> dict[str, Any]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key-not-used")
    llm: Any = chat_anthropic(AgentConfig())
    gw = ToolGateway(Ticket(id="T", from_email="a@example.com", subject="s", body="b"), ScriptedApprover())
    bound = llm.bind_tools(lc_tools(gw), strict=True, cache_control={"type": "ephemeral"})
    return llm._get_request_payload([system_message(), HumanMessage("hi")], **bound.kwargs)


def assert_payload_ok(payload: dict[str, Any]) -> None:
    assert payload["model"] == "claude-opus-5-5"
    assert payload["thinking"] == {"type": "adaptive"}
    assert payload["output_config"] == {"effort": "medium"}
    assert payload["betas"] == ["server-side-fallback-2026-07-01"] and payload["fallbacks"] == "default"
    for banned in ("temperature", "top_p", "top_k"):
        assert banned not in payload and banned not in payload.get("extra_body", {})
    assert payload.get("tool_choice", {"type": "auto"})["type"] == "auto"
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert [t["name"] for t in payload["tools"]][-1] == "submit_triage"
