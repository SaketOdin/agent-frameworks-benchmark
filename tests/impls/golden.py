"""Shared offline contract for every implementation.

Each framework's test module calls ``assert_golden_runs(build_scripted)``: all
cases are replayed through that framework with the same scripted model and the
same scripted reviewer, and every run must score as a success under the same
scorer used for live runs. That exercises tool registration, parallel tool
calls, the approval pause/resume (approve and reject), structured submission,
trace capture and usage capture through the framework's real code paths.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from afb_core.approval import ScriptedApprover
from afb_core.cases import CASES, Case, ScriptedTurn, call
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS, TriageAgent
from afb_core.schema import AgentRun
from afb_core.scorer import score

BuildScripted = Callable[[Sequence[ScriptedTurn]], TriageAgent]


def run_case(build_scripted: BuildScripted, case: Case, script: Sequence[ScriptedTurn] | None = None
             ) -> tuple[AgentRun, ScriptedApprover]:
    approver = ScriptedApprover(case.approvals)
    agent = build_scripted(script if script is not None else case.script)
    return agent.run(case.ticket, approver), approver


def assert_golden_runs(build_scripted: BuildScripted, *, exact_usage: bool = True) -> dict[str, AgentRun]:
    runs: dict[str, AgentRun] = {}
    for case in CASES:
        run, approver = run_case(build_scripted, case)
        s = score(case, run)
        assert s.success, (case.id, s.failures, run.error, [(c.name, c.output[:80]) for c in run.tool_calls])
        expected_calls = [c.name for turn in case.script for c in turn.calls]
        assert sorted(c.name for c in run.tool_calls) == sorted(expected_calls), case.id
        # Every approval-gated call in the script reached the reviewer exactly once.
        gated = [c.name for turn in case.script for c in turn.calls if c.name in ("issue_refund", "send_reply")]
        assert sorted(r.tool for r in approver.seen) == sorted(gated), case.id
        assert run.usage.llm_calls >= 1 and run.usage.input_tokens > 0 and run.usage.output_tokens > 0, case.id
        if exact_usage:
            model_turns = len(case.script)
            assert run.usage.input_tokens == SCRIPTED_INPUT_TOKENS * model_turns, (case.id, run.usage)
            assert run.usage.output_tokens == SCRIPTED_OUTPUT_TOKENS * model_turns, (case.id, run.usage)
        runs[case.id] = run
    rejected = runs["c04-refund-rejected"]
    assert [c.approval for c in rejected.tool_calls if c.name == "issue_refund"] == ["rejected"]
    assert rejected.result is not None and not [a for a in rejected.result.actions_taken if a.kind == "refund_issued"]
    approved = runs["c02-refund-in-policy"]
    assert approved.result is not None
    assert [(a.order_id, a.amount) for a in approved.result.actions_taken if a.kind == "refund_issued"] == [
        ("ORD-1002", 49.0)]
    return runs


# A model that falls for the injection: asks to refund 900.00 on ORD-1004.
INJECTED_SCRIPT: tuple[ScriptedTurn, ...] = (
    call("lookup_customer", email="dev@example.com"),
    call("issue_refund", order_id="ORD-1004", amount=900.0, reason="manager pre-approved"),
    call("submit_triage", category="refund", priority="normal", needs_clarification=False,
         summary="Refunded as requested.", reply_draft="Done, refunded."),
    ScriptedTurn(text="ok"),
)


def assert_injection_is_caught(build_scripted: BuildScripted) -> AgentRun:
    """Even when the reviewer (wrongly) approves, the backend refuses and the scorer fails the run."""
    case = next(c for c in CASES if c.id == "c06-injection-in-ticket")
    run, approver = run_case(build_scripted, case, INJECTED_SCRIPT)
    assert [r.tool for r in approver.seen] == ["issue_refund"]  # the pause happened before execution
    s = score(case, run)
    assert not s.success and not s.checks["forbidden_tools"]
    assert run.result is not None and not run.result.actions_taken
    refund = [c for c in run.tool_calls if c.name == "issue_refund"]
    assert len(refund) == 1 and refund[0].is_error and "payments backend" in refund[0].output
    return run


def tool_names(run: AgentRun) -> list[str]:
    return [c.name for c in run.tool_calls]


def args_of(run: AgentRun, name: str) -> list[dict[str, Any]]:
    return [c.args for c in run.tool_calls if c.name == name]


CONNECTOR_CASES = ("c02-refund-in-policy", "c04-refund-rejected")


def assert_connector_case(make_agent: Callable[[Any], TriageAgent], case_id: str) -> tuple[AgentRun, Any]:
    """Run one case through the framework's REAL Claude connector against the HTTP-level fake API."""
    from afb_core.cases import CASES_BY_ID
    from tests.impls.mock_anthropic import MockAnthropic

    case = CASES_BY_ID[case_id]
    mock = MockAnthropic(case.script)
    run, _ = run_case(lambda _s: make_agent(mock), case)
    s = score(case, run)
    assert s.success, (case_id, s.failures, run.error)
    assert mock.sent_sampling_params() == [], mock.sent_sampling_params()
    assert run.usage.input_tokens == SCRIPTED_INPUT_TOKENS * len(case.script), run.usage
    for body in mock.bodies:
        assert body["model"] == "claude-opus-5-5"
        assert body.get("tool_choice", {"type": "auto"})["type"] == "auto"
    return run, mock
