from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langchain.agents")
pytest.importorskip("langchain_anthropic")

from afb_core.cases import CASES_BY_ID  # noqa: E402
from afb_impls import langchain_impl  # noqa: E402
from tests.impls.golden import assert_golden_runs, assert_injection_is_caught, run_case  # noqa: E402
from tests.impls.lc_payload import assert_payload_ok, real_payload  # noqa: E402


def test_golden_cases() -> None:
    assert_golden_runs(langchain_impl.build_scripted)


def test_injection_is_caught() -> None:
    assert_injection_is_caught(langchain_impl.build_scripted)


def test_real_connector_payload(monkeypatch: Any) -> None:
    assert_payload_ok(real_payload(monkeypatch))


def test_middleware_settings_reach_bind_tools() -> None:
    case = CASES_BY_ID["c01-order-status"]
    agent = langchain_impl.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    model: Any = agent._model
    assert model.bound_kwargs["strict"] is True
    assert model.bound_kwargs["cache_control"] == {"type": "ephemeral"}
    assert [t.name for t in model.bound_tools][-1] == "submit_triage"
    # The system prompt arrives as a cache-marked block.
    assert model.requests[0][0].content[0]["cache_control"] == {"type": "ephemeral"}


def test_rejection_reaches_model_as_error_tool_message() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    agent = langchain_impl.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    model: Any = agent._model
    tool_msgs = [m for m in model.requests[4] if m.type == "tool"]
    assert tool_msgs[-1].status == "error" and "Rejected by human reviewer" in tool_msgs[-1].content


def test_forced_tool_choice_is_dropped_by_connector(monkeypatch: Any) -> None:
    """create_agent's ToolStrategy forces tool_choice="any" (a 400 on claude-opus-5-5).
    langchain-anthropic drops it, with a warning, only because `thinking` is set explicitly."""
    from afb_core.port import AgentConfig
    from afb_impls._langchain_common import chat_anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key-not-used")
    llm: Any = chat_anthropic(AgentConfig())
    with pytest.warns(UserWarning, match="tool_choice is forced"):
        bound = llm.bind_tools([{"name": "x", "description": "d", "input_schema": {"type": "object"}}],
                               tool_choice="any")
    assert "tool_choice" not in bound.kwargs


@pytest.mark.parametrize("case_id", ["c02-refund-in-policy", "c04-refund-rejected"])
def test_real_connector_over_http_mock(case_id: str, monkeypatch: Any) -> None:
    import anthropic

    from afb_core.port import AgentConfig
    from afb_impls._langchain_common import chat_anthropic
    from tests.impls.golden import assert_connector_case

    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key")

    def make(mock: Any) -> langchain_impl.LangChainAgent:
        llm: Any = chat_anthropic(AgentConfig())
        llm.__dict__["_client"] = anthropic.Anthropic(api_key="offline-test-key",
                                                      http_client=mock.client())
        return langchain_impl.LangChainAgent(model=llm)

    _, mock = assert_connector_case(make, case_id)
    assert mock.replayed_thinking()
    assert all(b["fallbacks"] == "default" and b["cache_control"] == {"type": "ephemeral"} for b in mock.bodies)
