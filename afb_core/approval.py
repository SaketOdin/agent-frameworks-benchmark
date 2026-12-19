"""Approvers: who answers when an agent pauses for human approval.

In the benchmark the "human" is scripted per test case, so runs are
reproducible and every implementation faces the same decisions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol

from afb_core.schema import ApprovalDecision, ApprovalRequest

Verdict = Literal["approve", "reject"]


class Approver(Protocol):
    def __call__(self, request: ApprovalRequest) -> ApprovalDecision: ...


class ScriptedApprover:
    """Approves or rejects by tool name; records every request it saw."""

    def __init__(self, policy: Mapping[str, Verdict] | None = None, default: Verdict = "approve",
                 reviewer: str = "scripted-approver") -> None:
        self.policy = dict(policy or {})
        self.default = default
        self.reviewer = reviewer
        self.seen: list[ApprovalRequest] = []

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        self.seen.append(request)
        verdict = self.policy.get(request.tool, self.default)
        if verdict == "approve":
            return ApprovalDecision(approved=True, reviewer=self.reviewer)
        return ApprovalDecision(approved=False, reviewer=self.reviewer,
                                reason=f"{request.tool} rejected by reviewer policy for this ticket")
