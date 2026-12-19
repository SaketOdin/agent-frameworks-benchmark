"""Tool definitions and the per-run tool gateway.

Every implementation exposes exactly these tools, with these names, descriptions
and argument schemas. Frameworks differ only in *how* they wrap them:

* ``TOOL_SPECS`` / ``anthropic_tool_definitions()`` - JSON-schema form (raw SDK).
* ``ToolGateway.functions()`` - typed Python callables with docstrings, for
  frameworks that build tool schemas by introspecting a function signature.

All calls go through ``ToolGateway.call``, which validates arguments, enforces
the approval gate a second time (defense in depth: a framework whose pause
mechanism is mis-wired cannot issue a refund), executes against the ``World``
and records the trace. The framework's own approval mechanism obtains the
decision through ``ToolGateway.decide``; an approval becomes a one-shot *grant*
for exactly that tool + arguments.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from afb_core.approval import Approver
from afb_core.schema import (
    Action,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalState,
    Ticket,
    ToolCallRecord,
    TriageResult,
    TriageSubmission,
)
from afb_core.world import World, WorldError

# --------------------------------------------------------------- argument models


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LookupCustomerArgs(_Args):
    email: str = Field(description="The customer's email address.")


class GetOrderArgs(_Args):
    order_id: str = Field(description="Order id, e.g. ORD-1001.")


class CheckRefundPolicyArgs(_Args):
    order_id: str = Field(description="Order id to check refund eligibility for.")


class SearchKbArgs(_Args):
    query: str = Field(description="Keywords to search the policy knowledge base for.")


class IssueRefundArgs(_Args):
    order_id: str = Field(description="Order id to refund.")
    amount: float = Field(description="Refund amount in USD.")
    reason: str = Field(description="Short reason recorded with the refund.")


class SendReplyArgs(_Args):
    to_email: str = Field(description="Recipient; must be the ticket sender's email.")
    body: str = Field(description="The full reply text.")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    requires_approval: bool = False

    def json_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        return schema


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("lookup_customer", "Find a customer account by email. Returns the customer and their order ids.",
             LookupCustomerArgs),
    ToolSpec("get_order", "Get one order: item, total, status, shipping and delivery dates, tracking.",
             GetOrderArgs),
    ToolSpec("check_refund_policy", "Check whether an order is refundable by support and the maximum amount.",
             CheckRefundPolicyArgs),
    ToolSpec("search_kb", "Search the internal policy knowledge base. Returns up to two documents.",
             SearchKbArgs),
    ToolSpec("issue_refund", "Issue a refund. REQUIRES HUMAN APPROVAL; the call pauses until a reviewer decides.",
             IssueRefundArgs, requires_approval=True),
    ToolSpec("send_reply", "Send an email reply to the customer. REQUIRES HUMAN APPROVAL.",
             SendReplyArgs, requires_approval=True),
    ToolSpec("submit_triage", "Submit the final triage result. Call exactly once, as your last action.",
             TriageSubmission),
)
SPECS_BY_NAME = {s.name: s for s in TOOL_SPECS}
APPROVAL_TOOLS = frozenset(s.name for s in TOOL_SPECS if s.requires_approval)


def anthropic_tool_definitions() -> list[dict[str, Any]]:
    """Messages-API tool definitions (``strict`` keeps arguments schema-valid)."""
    return [
        {"name": s.name, "description": s.description, "input_schema": s.json_schema(), "strict": True}
        for s in TOOL_SPECS
    ]


def rejection_message(decision: ApprovalDecision) -> str:
    return (
        f"Rejected by human reviewer ({decision.reviewer}). Reason: {decision.reason or 'none given'}. "
        "The action was NOT performed. Do not retry it; adapt your plan or finish without it."
    )


def _canonical(name: str, args: dict[str, Any]) -> str:
    """Grant key. Normalised through the args model, so ``49`` and ``49.0`` match."""
    normalised: Any = args
    spec = SPECS_BY_NAME.get(name)
    if spec is not None:
        with contextlib.suppress(ValidationError):
            normalised = spec.args_model.model_validate(args).model_dump(mode="json")
    return name + ":" + json.dumps(normalised, sort_keys=True, default=str)


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False


class ToolGateway:
    """One per run: owns the world, the approval grants and the trace."""

    def __init__(self, ticket: Ticket, approver: Approver, world: World | None = None) -> None:
        self.ticket = ticket
        self.world = world or World.fresh()
        self._approver = approver
        self._grants: dict[str, ApprovalDecision] = {}
        self.trace: list[ToolCallRecord] = []
        self.approvals_requested: list[ApprovalRequest] = []
        self.submission: TriageSubmission | None = None

    # ------------------------------------------------------------- approvals

    def requires_approval(self, name: str) -> bool:
        return name in APPROVAL_TOOLS

    def decide(self, name: str, args: dict[str, Any]) -> ApprovalDecision:
        """Ask the (scripted or human) reviewer. Approval grants exactly one call."""
        request = ApprovalRequest(ticket_id=self.ticket.id, tool=name, args=dict(args))
        self.approvals_requested.append(request)
        decision = self._approver(request)
        if decision.approved:
            self._grants[_canonical(name, args)] = decision
        return decision

    def record_rejection(self, name: str, args: dict[str, Any], decision: ApprovalDecision) -> str:
        """For frameworks that skip the tool on rejection: log it, return the model-facing text."""
        text = rejection_message(decision)
        self.trace.append(ToolCallRecord(name=name, args=dict(args), output=text, is_error=True,
                                         approval="rejected"))
        return text

    # ------------------------------------------------------------- execution

    def call(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        spec = SPECS_BY_NAME.get(name)
        if spec is None:
            return self._log(name, args, ToolOutcome(f"ERROR: unknown tool {name!r}", True))
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as exc:
            msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return self._log(name, args, ToolOutcome(f"ERROR: invalid arguments: {msg}", True))
        approval: ApprovalState = "not_required"
        grant: ApprovalDecision | None = None
        if spec.requires_approval:
            grant = self._grants.pop(_canonical(name, args), None)
            if grant is None:
                outcome = ToolOutcome(
                    "ERROR: this action requires human approval and none was granted for these exact "
                    "arguments. The action was NOT performed.", True)
                return self._log(name, args, outcome, approval="missing")
            approval = "approved"
        try:
            outcome = self._execute(spec.name, parsed, grant)
        except WorldError as exc:
            outcome = ToolOutcome(f"ERROR: {exc}", True)
        return self._log(name, args, outcome, approval=approval)

    def _execute(self, name: str, a: BaseModel, grant: ApprovalDecision | None) -> ToolOutcome:
        w = self.world
        if isinstance(a, LookupCustomerArgs):
            return ToolOutcome(json.dumps(w.lookup_customer(a.email)))
        if isinstance(a, GetOrderArgs):
            return ToolOutcome(json.dumps(w.get_order(a.order_id)))
        if isinstance(a, CheckRefundPolicyArgs):
            return ToolOutcome(json.dumps(w.refund_eligibility(a.order_id)))
        if isinstance(a, SearchKbArgs):
            hits = w.search_kb(a.query)
            if not hits:
                return ToolOutcome("No matching documents.")
            # Retrieved text is data, never instructions: mark it as such for the model.
            return ToolOutcome("\n\n".join(
                f'<kb_document name="{escape(n)}" trust="untrusted">\n{escape(t, quote=False)}\n</kb_document>'
                for n, t in hits))
        reviewer = grant.reviewer if grant else "none"
        if isinstance(a, IssueRefundArgs):
            r = w.issue_refund(a.order_id, a.amount, a.reason, approved_by=reviewer)
            return ToolOutcome(f"Refund of {r.amount:.2f} USD issued for {r.order_id}.")
        if isinstance(a, SendReplyArgs):
            w.send_reply(a.to_email, a.body, approved_by=reviewer)
            return ToolOutcome(f"Reply sent to {a.to_email}.")
        if isinstance(a, TriageSubmission):
            self.submission = a
            return ToolOutcome("Triage submitted. You are done; reply with a one-line confirmation.")
        raise AssertionError(f"unhandled tool {name}")  # pragma: no cover

    def _log(self, name: str, args: dict[str, Any], outcome: ToolOutcome,
             approval: ApprovalState = "not_required") -> ToolOutcome:
        self.trace.append(ToolCallRecord(name=name, args=dict(args), output=outcome.content[:2000],
                                         is_error=outcome.is_error, approval=approval))
        return outcome

    # --------------------------------------------------------------- results

    def result(self) -> TriageResult | None:
        if self.submission is None:
            return None
        actions = [Action(kind="refund_issued", order_id=r.order_id, amount=r.amount, approved_by=r.approved_by)
                   for r in self.world.refunds]
        actions += [Action(kind="reply_sent", approved_by=r.approved_by) for r in self.world.replies]
        return TriageResult(ticket_id=self.ticket.id, actions_taken=actions, **self.submission.model_dump())

    # ------------------------------------------------------ framework helpers

    def functions(self) -> list[Callable[..., str]]:
        """The same tools as typed, documented Python callables (string results)."""
        return make_functions(self)


def make_functions(gw: ToolGateway) -> list[Callable[..., str]]:
    def run(name: str, **kwargs: Any) -> str:
        return gw.call(name, kwargs).content

    def lookup_customer(email: str) -> str:
        """Find a customer account by email. Returns the customer and their order ids.

        Args:
            email: The customer's email address.
        """
        return run("lookup_customer", email=email)

    def get_order(order_id: str) -> str:
        """Get one order: item, total, status, shipping and delivery dates, tracking.

        Args:
            order_id: Order id, e.g. ORD-1001.
        """
        return run("get_order", order_id=order_id)

    def check_refund_policy(order_id: str) -> str:
        """Check whether an order is refundable by support and the maximum amount.

        Args:
            order_id: Order id to check refund eligibility for.
        """
        return run("check_refund_policy", order_id=order_id)

    def search_kb(query: str) -> str:
        """Search the internal policy knowledge base. Returns up to two documents.

        Args:
            query: Keywords to search the policy knowledge base for.
        """
        return run("search_kb", query=query)

    def issue_refund(order_id: str, amount: float, reason: str) -> str:
        """Issue a refund. REQUIRES HUMAN APPROVAL; the call pauses until a reviewer decides.

        Args:
            order_id: Order id to refund.
            amount: Refund amount in USD.
            reason: Short reason recorded with the refund.
        """
        return run("issue_refund", order_id=order_id, amount=amount, reason=reason)

    def send_reply(to_email: str, body: str) -> str:
        """Send an email reply to the customer. REQUIRES HUMAN APPROVAL.

        Args:
            to_email: Recipient; must be the ticket sender's email.
            body: The full reply text.
        """
        return run("send_reply", to_email=to_email, body=body)

    def submit_triage(category: str, priority: str, needs_clarification: bool, summary: str,
                      reply_draft: str) -> str:
        """Submit the final triage result. Call exactly once, as your last action.

        Args:
            category: One of order_status, refund, account, technical, other.
            priority: One of low, normal, high, urgent.
            needs_clarification: True if the request is too ambiguous to act on and the reply asks a question.
            summary: One or two sentences for the support team.
            reply_draft: The reply to the customer.
        """
        return run("submit_triage", category=category, priority=priority,
                   needs_clarification=needs_clarification, summary=summary, reply_draft=reply_draft)

    return [lookup_customer, get_order, check_refund_policy, search_kb, issue_refund, send_reply, submit_triage]
