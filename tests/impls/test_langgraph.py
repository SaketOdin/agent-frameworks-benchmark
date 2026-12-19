from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_anthropic")

from afb_core.cases import CASES_BY_ID  # noqa: E402
from afb_impls import langgraph_impl  # noqa: E402
from tests.impls.golden import assert_golden_runs, assert_injection_is_caught, run_case  # noqa: E402
from tests.impls.lc_payload import assert_payload_ok, real_payload  # noqa: E402


def test_golden_cases() -> None:
    assert_golden_runs(langgraph_impl.build_scripted)


def test_injection_is_caught() -> None:
    assert_injection_is_caught(langgraph_impl.build_scripted)


def test_real_connector_payload(monkeypatch: Any) -> None:
    payload = real_payload(monkeypatch)
    assert_payload_ok(payload)
    assert all(t.get("strict") for t in payload["tools"])
    assert payload["cache_control"] == {"type": "ephemeral"}


def test_graph_really_pauses_at_interrupt() -> None:
    """Drive the graph by hand: it must stop before issue_refund runs, with state checkpointed."""
    from langchain_core.messages import HumanMessage
    from langgraph.types import Command

    from afb_core.approval import ScriptedApprover
    from afb_core.tools import ToolGateway

    case = CASES_BY_ID["c02-refund-in-policy"]
    agent = langgraph_impl.build_scripted(case.script)
    gw = ToolGateway(case.ticket, ScriptedApprover())
    graph = agent._graph(gw)
    cfg: Any = {"configurable": {"thread_id": "t1"}}
    out = graph.invoke({"messages": [HumanMessage("x")], "decisions": {}}, cfg, version="v2")
    [pending] = out.interrupts
    assert pending.value["tool"] == "issue_refund"
    assert graph.get_state(cfg).next == ("approve",)
    assert not gw.world.refunds and "issue_refund" not in [c.name for c in gw.trace]
    decision = gw.decide("issue_refund", dict(pending.value["args"]))
    out = graph.invoke(Command(resume={pending.id: decision.model_dump()}), cfg, version="v2")
    assert gw.world.refunds and out.interrupts[0].value["tool"] == "send_reply"


def test_rejection_reaches_model_as_error_tool_message() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    agent = langgraph_impl.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    model: Any = agent._model
    tool_msgs = [m for m in model.requests[4] if m.type == "tool"]
    assert tool_msgs[-1].status == "error" and "Rejected by human reviewer" in tool_msgs[-1].content


@pytest.mark.parametrize("case_id", ["c02-refund-in-policy", "c04-refund-rejected"])
def test_real_connector_over_http_mock(case_id: str, monkeypatch: Any) -> None:
    import anthropic

    from afb_core.port import AgentConfig
    from afb_impls._langchain_common import chat_anthropic
    from tests.impls.golden import assert_connector_case

    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-key")

    def make(mock: Any) -> langgraph_impl.LangGraphAgent:
        llm: Any = chat_anthropic(AgentConfig())
        llm.__dict__["_client"] = anthropic.Anthropic(api_key="offline-test-key",
                                                      http_client=mock.client())
        return langgraph_impl.LangGraphAgent(model=llm)

    _, mock = assert_connector_case(make, case_id)
    assert mock.replayed_thinking()
    assert all(b["fallbacks"] == "default" and b["output_config"] == {"effort": "medium"} for b in mock.bodies)
