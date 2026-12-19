from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("google.adk")

from afb_core.cases import CASES_BY_ID  # noqa: E402
from afb_impls import google_adk_impl  # noqa: E402
from tests.impls.golden import assert_golden_runs, assert_injection_is_caught, run_case  # noqa: E402


def test_golden_cases() -> None:
    assert_golden_runs(google_adk_impl.build_scripted)


def test_injection_is_caught() -> None:
    assert_injection_is_caught(google_adk_impl.build_scripted)


def test_rejection_reaches_model() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    agent = google_adk_impl.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    model: Any = agent._model
    responses = [p.function_response for c in model.requests[4].contents for p in (c.parts or [])
                 if p.function_response and p.function_response.name == "issue_refund"]
    assert responses and "rejected" in str(responses[-1].response)


@pytest.mark.parametrize("case_id", ["c02-refund-in-policy", "c04-refund-rejected"])
def test_real_connector_over_http_mock(case_id: str) -> None:
    import anthropic

    from tests.impls.golden import assert_connector_case

    def make(mock: Any) -> google_adk_impl.GoogleAdkAgent:
        client = anthropic.AsyncAnthropic(api_key="offline-test-key", http_client=mock.async_client())
        return google_adk_impl.GoogleAdkAgent(model=google_adk_impl.ClaudeForAdk(
            model="claude-opus-5-5", max_tokens=16_000, client=client))

    _, mock = assert_connector_case(make, case_id)
    for b in mock.bodies:
        assert b["thinking"]["type"] == "adaptive" and b["output_config"] == {"effort": "medium"}
        assert b["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in mock.requests[0]["headers"]["anthropic-beta"]
    assert mock.replayed_thinking()
