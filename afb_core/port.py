"""The one port every implementation implements.

    agent.run(ticket, approver) -> AgentRun

``AgentRun`` carries the validated ``TriageResult`` (or ``None``), the tool-call
trace, approval requests, token usage and latency. The trace and the actions
come from the shared ``ToolGateway``, never from the framework's own logs, so
all six implementations are measured by the same instrument.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Protocol

from afb_core.approval import Approver
from afb_core.schema import AgentRun, Ticket, Usage
from afb_core.tools import ToolGateway

DEFAULT_MODEL = "claude-opus-5-5"

# Scripted fake models report this usage per call so tests can assert that each
# framework's usage plumbing actually reaches the AgentRun.
SCRIPTED_INPUT_TOKENS = 1_000
SCRIPTED_OUTPUT_TOKENS = 100


@dataclass(frozen=True)
class AgentConfig:
    model: str = field(default_factory=lambda: os.environ.get("AFB_MODEL", DEFAULT_MODEL))
    effort: str = field(default_factory=lambda: os.environ.get("AFB_EFFORT", "medium"))
    max_tokens: int = 16_000
    max_turns: int = 15


class TriageAgent(Protocol):
    name: str

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun: ...


class RunClock:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def elapsed(self) -> float:
        return round(time.perf_counter() - self.t0, 4)


def finish(
    impl: str,
    gateway: ToolGateway,
    usage: Usage,
    clock: RunClock,
    model: str,
    *,
    error: str | None = None,
    stop_reason: str | None = None,
) -> AgentRun:
    result = gateway.result()
    if result is None and error is None:
        error = "agent finished without calling submit_triage"
    return AgentRun(
        impl=impl,
        ticket_id=gateway.ticket.id,
        result=result,
        tool_calls=list(gateway.trace),
        approvals_requested=list(gateway.approvals_requested),
        usage=usage,
        latency_s=clock.elapsed(),
        model=model,
        error=error,
        stop_reason=stop_reason,
    )
