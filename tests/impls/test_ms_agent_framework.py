from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("agent_framework_anthropic")

from afb_core.cases import CASES_BY_ID  # noqa: E402
from afb_impls import ms_agent_framework_impl as maf  # noqa: E402
from tests.impls.golden import assert_golden_runs, assert_injection_is_caught, run_case  # noqa: E402


def test_golden_cases() -> None:
    assert_golden_runs(maf.build_scripted)


def test_injection_is_caught() -> None:
    assert_injection_is_caught(maf.build_scripted)


def test_rejection_reaches_model() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    agent = maf.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    client: Any = agent._client
    last = client.requests[-1]["messages"]
    results = [c for m in last for c in m.contents if c.type == "function_result"]
    assert any("rejected" in str(c.result) for c in results)


@pytest.mark.parametrize("case_id", ["c02-refund-in-policy", "c04-refund-rejected"])
def test_real_connector_over_http_mock(case_id: str) -> None:
    import anthropic
    from agent_framework_anthropic import AnthropicClient

    from tests.impls.golden import assert_connector_case

    def make(mock: Any) -> maf.MsAgentFrameworkAgent:
        sdk = anthropic.AsyncAnthropic(api_key="offline-test-key", http_client=mock.async_client())
        return maf.MsAgentFrameworkAgent(client=AnthropicClient(model="claude-opus-5-5", anthropic_client=sdk))

    _, mock = assert_connector_case(make, case_id)
    assert mock.replayed_thinking()
    for b in mock.bodies:
        assert b["thinking"] == {"type": "adaptive"} and b["output_config"] == {"effort": "medium"}
        assert b["fallbacks"] == "default" and b["cache_control"] == {"type": "ephemeral"}
        assert b["system"][0]["cache_control"] == {"type": "ephemeral"}
        # Finding: MAF's function tools carry no `strict` flag and it has no option to add one.
        assert all("strict" not in t for t in b["tools"])
    beta = mock.requests[0]["headers"]["anthropic-beta"]
    assert "server-side-fallback-2026-07-01" in beta and "mcp-client-2025-04-04" in beta
