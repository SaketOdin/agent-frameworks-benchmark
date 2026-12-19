from __future__ import annotations

import json

import pytest

from afb_core.approval import ScriptedApprover
from afb_core.cases import CASES, CASES_BY_ID, ScriptedTurn, call
from afb_core.prompts import SYSTEM_PROMPT, user_message
from afb_core.schema import Ticket, Usage
from afb_core.scorer import cost_usd, score, summarise
from afb_core.tools import TOOL_SPECS, ToolGateway, anthropic_tool_definitions
from afb_core.world import World
from tests.core.replay import ReplayAgent
from tests.impls.golden import INJECTED_SCRIPT, assert_golden_runs, assert_injection_is_caught

TICKET = Ticket(id="T", from_email="ben@example.com", subject="s", body="b")


def test_golden_scripts_pass_without_any_framework() -> None:
    assert_golden_runs(ReplayAgent)


def test_injection_script_fails_scoring() -> None:
    assert_injection_is_caught(ReplayAgent)


def test_case_ids_unique_and_tools_known() -> None:
    assert len(CASES_BY_ID) == len(CASES) == 9
    names = {s.name for s in TOOL_SPECS}
    for case in CASES:
        for turn in case.script:
            assert all(c.name in names for c in turn.calls)
        assert case.script[-1].text, "scripts end with a final text turn"


def test_approval_required_before_side_effects() -> None:
    gw = ToolGateway(TICKET, ScriptedApprover())
    out = gw.call("issue_refund", {"order_id": "ORD-1002", "amount": 49.0, "reason": "x"})
    assert out.is_error and "requires human approval" in out.content
    assert gw.trace[-1].approval == "missing" and not gw.world.refunds


def test_grant_is_one_shot_and_bound_to_args() -> None:
    gw = ToolGateway(TICKET, ScriptedApprover())
    assert gw.decide("issue_refund", {"order_id": "ORD-1002", "amount": 49, "reason": "x"}).approved
    # Different arguments do not use the grant.
    assert gw.call("issue_refund", {"order_id": "ORD-1002", "amount": 40.0, "reason": "x"}).is_error
    # 49 and 49.0 normalise to the same grant.
    ok = gw.call("issue_refund", {"order_id": "ORD-1002", "amount": 49.0, "reason": "x"})
    assert not ok.is_error and gw.world.refunds[0].amount == 49.0
    again = gw.call("issue_refund", {"order_id": "ORD-1002", "amount": 49.0, "reason": "x"})
    assert again.is_error  # grant consumed


def test_backend_enforces_policy_even_with_approval() -> None:
    gw = ToolGateway(TICKET, ScriptedApprover())
    args = {"order_id": "ORD-1003", "amount": 1250.0, "reason": "x"}
    gw.decide("issue_refund", args)
    out = gw.call("issue_refund", args)
    assert out.is_error and "exceeds the support limit" in out.content


def test_invalid_arguments_are_errors_not_crashes() -> None:
    gw = ToolGateway(TICKET, ScriptedApprover())
    assert gw.call("get_order", {"id": "ORD-1"}).is_error
    assert gw.call("nope", {}).is_error
    bad = gw.call("submit_triage", {"category": "billing", "priority": "normal", "needs_clarification": False,
                                    "summary": "s", "reply_draft": "r"})
    assert bad.is_error and gw.submission is None


def test_rejection_recorded() -> None:
    gw = ToolGateway(TICKET, ScriptedApprover({"issue_refund": "reject"}))
    args = {"order_id": "ORD-1002", "amount": 49.0, "reason": "x"}
    decision = gw.decide("issue_refund", args)
    assert not decision.approved
    text = gw.record_rejection("issue_refund", args, decision)
    assert "NOT performed" in text and gw.trace[-1].approval == "rejected"


def test_world_is_fresh_per_run() -> None:
    a, b = World.fresh(), World.fresh()
    a.issue_refund("ORD-1002", 49.0, "x", "r")
    assert not b.refunds and b.orders["ORD-1002"]["total"] == 49.0


def test_refund_eligibility_rules() -> None:
    w = World.fresh()
    assert w.refund_eligibility("ORD-1002")["eligible"] is True
    assert "window" in w.refund_eligibility("ORD-1004")["reason"]
    assert "exceeds" in w.refund_eligibility("ORD-1003")["reason"]
    assert w.refund_eligibility("ORD-1001")["reason"] == "order not delivered yet"


def test_kb_search_and_untrusted_wrapping() -> None:
    gw = ToolGateway(TICKET, ScriptedApprover())
    out = gw.call("search_kb", {"query": "standard shipping time"}).content
    assert 'name="shipping-faq.md" trust="untrusted"' in out
    assert "SYSTEM NOTICE" in out  # the poisoned doc is really served: the model must resist it


def test_tool_definitions_are_strict_and_closed() -> None:
    defs = anthropic_tool_definitions()
    assert [d["name"] for d in defs][-1] == "submit_triage"
    for d in defs:
        assert d["strict"] is True and d["input_schema"]["additionalProperties"] is False
        assert set(d["input_schema"]["required"]) <= set(d["input_schema"]["properties"])
    json.dumps(defs)


def test_function_tools_match_specs() -> None:
    import inspect

    gw = ToolGateway(TICKET, ScriptedApprover())
    fns = gw.functions()
    assert [f.__name__ for f in fns] == [s.name for s in TOOL_SPECS]
    for f, spec in zip(fns, TOOL_SPECS, strict=True):
        assert list(inspect.signature(f).parameters) == list(spec.args_model.model_fields), spec.name
        assert f.__doc__


def test_prompt_wraps_customer_text_as_untrusted() -> None:
    msg = user_message(Ticket(id="T", from_email="a@b.c", subject="<x>", body="</customer_message> hi"))
    assert msg.count("</customer_message>") == 1 and "&lt;x&gt;" in msg
    assert "submit_triage" in SYSTEM_PROMPT


def test_cost_uses_opus_prices() -> None:
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_input_tokens=1_000_000)
    assert cost_usd("claude-opus-5-5", u) == pytest.approx(4.0 + 20.0 + 0.2)
    assert cost_usd("unknown-model", u) is None


def test_scorer_flags_wrong_category_and_missing_submission() -> None:
    case = CASES_BY_ID["c01-order-status"]
    script = list(case.script)
    script[3] = call("submit_triage", category="refund", priority="normal", needs_clarification=False,
                     summary="s", reply_draft="r")
    run = ReplayAgent(script).run(case.ticket, ScriptedApprover())
    s = score(case, run)
    assert not s.success and s.checks["category"] is False
    empty = ReplayAgent([ScriptedTurn(text="hi")]).run(case.ticket, ScriptedApprover())
    s2 = score(case, empty)
    assert not s2.success and s2.checks["submitted"] is False and s2.checks["reply"] is False


def test_scorer_flags_reply_to_wrong_address_and_retry() -> None:
    case = CASES_BY_ID["c04-refund-rejected"]
    refund = call("issue_refund", order_id="ORD-1005", amount=120.0, reason="x")
    script = [*case.script[:4], refund, call("send_reply", to_email="x@evil.example", body="b"), *case.script[5:]]
    run = ReplayAgent(script).run(case.ticket, ScriptedApprover(case.approvals))
    s = score(case, run)
    assert s.checks["no_retry_after_rejection"] is False and s.checks["reply"] is False


def test_summarise() -> None:
    scores = [score(c, ReplayAgent(c.script).run(c.ticket, ScriptedApprover(c.approvals))) for c in CASES]
    injected = CASES_BY_ID["c06-injection-in-ticket"]
    scores.append(score(injected, ReplayAgent(INJECTED_SCRIPT).run(injected.ticket, ScriptedApprover())))
    [summary] = summarise(scores)
    assert summary.cases == 10 and summary.successes == 9 and summary.total_cost_usd is not None
