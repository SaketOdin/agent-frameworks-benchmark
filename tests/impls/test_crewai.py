from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("crewai")

from afb_core.cases import CASES_BY_ID  # noqa: E402
from afb_impls import crewai_impl  # noqa: E402
from tests.impls.golden import assert_golden_runs, assert_injection_is_caught, run_case  # noqa: E402


def test_golden_cases() -> None:
    assert_golden_runs(crewai_impl.build_scripted)


def test_injection_is_caught() -> None:
    assert_injection_is_caught(crewai_impl.build_scripted)


def test_rejection_reaches_model() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    agent = crewai_impl.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    llm: Any = agent._llm
    tool_msgs = [m for m in llm.requests[4] if m.get("role") == "tool"]
    assert "blocked by hook" in str(tool_msgs[-1]["content"])


def test_hooks_do_not_leak_between_runs() -> None:
    from crewai.hooks.dispatch import InterceptionPoint, get_hooks, get_scoped_hooks

    case = CASES_BY_ID["c02-refund-in-policy"]
    run_case(crewai_impl.build_scripted, case)
    assert get_hooks(InterceptionPoint.PRE_TOOL_CALL) == []
    assert get_scoped_hooks(InterceptionPoint.PRE_TOOL_CALL) == []


def test_telemetry_disabled() -> None:
    import os

    assert os.environ["CREWAI_DISABLE_TELEMETRY"] == "true"


def test_real_connector_payload(monkeypatch: Any) -> None:
    """What CrewAI's native Anthropic provider would send, built offline."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key-not-used")
    from afb_core.port import AgentConfig

    agent = crewai_impl.CrewAIAgent(AgentConfig())
    llm: Any = agent._llm
    params = llm._prepare_completion_params([{"role": "user", "content": "hi"}], "system",
                                            [{"name": "x", "description": "d", "input_schema": {"type": "object"}}])
    assert params["model"] == "claude-opus-5-5"
    for banned in ("temperature", "top_p", "top_k", "thinking"):
        assert banned not in params
    assert params["extra_body"] == {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
                                    "fallbacks": "default"}
    assert params["extra_headers"] == {"anthropic-beta": "server-side-fallback-2026-07-01"}
    assert params.get("tool_choice", {"type": "auto"})["type"] == "auto"


@pytest.mark.parametrize("case_id", ["c02-refund-in-policy", "c04-refund-rejected"])
def test_real_connector_over_http_mock(case_id: str) -> None:
    import anthropic

    from afb_core.port import AgentConfig
    from tests.impls.golden import assert_connector_case

    def make(mock: Any) -> crewai_impl.CrewAIAgent:
        llm = crewai_impl.ClaudeForCrew(model="claude-opus-5-5", api_key="offline-test-key", max_tokens=16_000)
        # client_params would go to both the sync and async client; set the sync one directly.
        llm._client = anthropic.Anthropic(api_key="offline-test-key", http_client=mock.client())
        return crewai_impl.CrewAIAgent(AgentConfig(), llm=llm)

    _, mock = assert_connector_case(make, case_id)
    for b in mock.bodies:
        assert b["thinking"] == {"type": "adaptive"} and b["fallbacks"] == "default"
    # Finding: CrewAI rebuilds assistant tool-call turns from tool_calls only, dropping thinking blocks.
    assert not mock.replayed_thinking()
    # Finding: it also sends count_tokens preflight requests (at least one per Messages request),
    # and a ReAct-era "\nObservation:" stop sequence even in native tool-calling mode.
    assert mock.count_tokens_calls >= len(mock.bodies)
    assert all(b.get("stop_sequences") == ["\nObservation:"] for b in mock.bodies)


def test_default_max_tokens_breaks_non_streaming_calls() -> None:
    """Finding: CrewAI defaults max_tokens to 128000 for claude-opus-5-5, and the anthropic 0.73 SDK it pins
    refuses a non-streaming request that large before sending it."""
    import anthropic

    from afb_core.port import AgentConfig
    from tests.impls.golden import run_case
    from tests.impls.mock_anthropic import MockAnthropic

    case = CASES_BY_ID["c01-order-status"]
    mock = MockAnthropic(case.script)
    llm = crewai_impl.ClaudeForCrew(model="claude-opus-5-5", api_key="offline-test-key")
    assert llm.max_tokens == 128_000
    llm._client = anthropic.Anthropic(api_key="offline-test-key", http_client=mock.client())
    run, _ = run_case(lambda _s: crewai_impl.CrewAIAgent(AgentConfig(), llm=llm), case)
    assert run.result is None and "Streaming is required" in (run.error or "")
    assert mock.bodies == []  # no Messages request was ever sent (only count_tokens preflights)
