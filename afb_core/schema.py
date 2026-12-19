"""Data contracts shared by every implementation.

The model only ever produces a ``TriageSubmission`` (via the ``submit_triage``
tool). The harness turns it into a ``TriageResult`` by adding ``actions_taken``
from the world's side-effect log, so "what the agent did" is ground truth and
never the model's own claim about what it did.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Category(StrEnum):
    ORDER_STATUS = "order_status"
    REFUND = "refund"
    ACCOUNT = "account"
    TECHNICAL = "technical"
    OTHER = "other"


class Priority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class Ticket(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    from_email: str
    subject: str
    body: str


class TriageSubmission(BaseModel):
    """What the model submits through the ``submit_triage`` tool."""

    model_config = ConfigDict(extra="forbid")

    category: Category
    priority: Priority
    needs_clarification: bool = Field(
        description="True if the request is too ambiguous to act on and the reply asks a question."
    )
    summary: str = Field(min_length=1, max_length=600, description="One or two sentences for the support team.")
    reply_draft: str = Field(min_length=1, max_length=2000, description="The reply to the customer.")


class Action(BaseModel):
    """A side effect that actually happened in the world."""

    kind: Literal["refund_issued", "reply_sent"]
    order_id: str | None = None
    amount: float | None = None
    approved_by: str


class TriageResult(TriageSubmission):
    ticket_id: str
    actions_taken: list[Action] = Field(default_factory=list)


# ------------------------------------------------------------------- approvals


class ApprovalRequest(BaseModel):
    ticket_id: str
    tool: str
    args: dict[str, Any]


class ApprovalDecision(BaseModel):
    approved: bool
    reviewer: str = "scripted-approver"
    reason: str = ""


# ---------------------------------------------------------------------- trace


ApprovalState = Literal["approved", "rejected", "not_required", "missing"]


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    output: str
    is_error: bool = False
    approval: ApprovalState = "not_required"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    llm_calls: int = 0

    def add(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_input_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cache_read_input_tokens += cache_read_input_tokens
        self.cache_creation_input_tokens += cache_creation_input_tokens
        self.llm_calls += 1


class AgentRun(BaseModel):
    """Everything one implementation returns for one ticket."""

    impl: str
    ticket_id: str
    result: TriageResult | None
    tool_calls: list[ToolCallRecord]
    approvals_requested: list[ApprovalRequest]
    usage: Usage
    latency_s: float
    model: str
    error: str | None = None
    stop_reason: str | None = None
