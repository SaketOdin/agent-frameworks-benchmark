"""A framework-free executor that plays a script straight through the gateway.

It proves the cases and golden scripts are self-consistent with the scorer
without any LLM or framework in the way.
"""

from __future__ import annotations

from collections.abc import Sequence

from afb_core.approval import Approver
from afb_core.cases import ScriptedTurn
from afb_core.port import RunClock, finish
from afb_core.schema import AgentRun, Ticket, Usage
from afb_core.tools import ToolGateway


class ReplayAgent:
    name = "replay"

    def __init__(self, script: Sequence[ScriptedTurn]) -> None:
        self.script = script

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw, usage, clock = ToolGateway(ticket, approver), Usage(), RunClock()
        for turn in self.script:
            usage.add(1000, 100)
            for c in turn.calls:
                args = dict(c.args)
                if gw.requires_approval(c.name):
                    decision = gw.decide(c.name, args)
                    if not decision.approved:
                        gw.record_rejection(c.name, args, decision)
                        continue
                gw.call(c.name, args)
        return finish(self.name, gw, usage, clock, "claude-opus-5-5")


def build_scripted(script: Sequence[ScriptedTurn]) -> ReplayAgent:
    return ReplayAgent(script)


def build() -> ReplayAgent:
    raise RuntimeError("the replay agent has no live mode")
