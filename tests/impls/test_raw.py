from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("anthropic")

from afb_core.cases import CASES_BY_ID  # noqa: E402
from afb_impls import raw_sdk  # noqa: E402
from tests.impls.golden import assert_golden_runs, assert_injection_is_caught, run_case  # noqa: E402


def test_golden_cases() -> None:
    assert_golden_runs(raw_sdk.build_scripted)


def test_injection_is_caught() -> None:
    assert_injection_is_caught(raw_sdk.build_scripted)


def test_request_shape_matches_model_rules() -> None:
    case = CASES_BY_ID["c02-refund-in-policy"]
    agent = raw_sdk.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    reqs = agent._client.messages.requests
    first = reqs[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "medium"}
    assert first["fallbacks"] == "default" and first["betas"] == ["server-side-fallback-2026-07-01"]
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    for banned in ("temperature", "top_p", "top_k", "tool_choice"):
        assert banned not in first
    assert all(t["strict"] for t in first["tools"])
    # Full assistant content (thinking included) is appended back each turn.
    second_turn_history = reqs[1]["messages"]
    assert second_turn_history[1]["content"][0]["type"] == "thinking"
    # Parallel calls: both results come back in one user message.
    parallel = reqs[2]["messages"][-1]["content"]
    assert [b["type"] for b in parallel] == ["tool_result", "tool_result"]


def test_rejection_is_sent_back_as_error_result() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    agent = raw_sdk.build_scripted(case.script)
    run_case(lambda _s: agent, case)
    reqs = agent._client.messages.requests
    after_refund = reqs[4]["messages"][-1]["content"][0]
    assert after_refund["is_error"] is True and "Rejected by human reviewer" in after_refund["content"]


def test_refusal_is_reported_not_parsed() -> None:
    from anthropic.types.beta import BetaMessage

    class Refusing:
        def __init__(self) -> None:
            self.beta = self
            self.messages = self

        def create(self, **kwargs: object) -> BetaMessage:
            return BetaMessage.model_validate({
                "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
                "stop_reason": "refusal", "stop_sequence": None,
                "stop_details": {"type": "refusal", "category": "cyber", "explanation": None},
                "usage": {"input_tokens": 10, "output_tokens": 0}})

    case = CASES_BY_ID["c01-order-status"]
    run, _ = run_case(lambda _s: raw_sdk.RawSdkAgent(client=Refusing()), case)
    assert run.result is None and run.error == "refusal (cyber)" and run.stop_reason == "refusal"


@pytest.mark.parametrize("case_id", ["c02-refund-in-policy", "c04-refund-rejected"])
def test_real_sdk_over_http_mock(case_id: str) -> None:
    import anthropic

    from tests.impls.golden import assert_connector_case

    def make(mock: Any) -> raw_sdk.RawSdkAgent:
        return raw_sdk.RawSdkAgent(client=anthropic.Anthropic(api_key="offline-test-key", http_client=mock.client()))

    _, mock = assert_connector_case(make, case_id)
    assert mock.replayed_thinking()
    first = mock.requests[0]
    assert first["path"] == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in first["headers"]["anthropic-beta"]
    assert first["body"]["fallbacks"] == "default" and first["body"]["thinking"] == {"type": "adaptive"}
