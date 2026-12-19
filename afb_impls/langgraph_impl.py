"""LangGraph: an explicit StateGraph with a human-approval node.

    START -> agent --(tool calls)--> approve --> tools --> agent
                   \\--(no tool calls)--> END

``approve`` calls ``interrupt()`` once per approval-gated tool call. With a
checkpointer, the graph stops, ``invoke`` returns the pending interrupts, and the
driver resumes with ``Command(resume=...)``. The approve node has no side effects
because LangGraph re-runs an interrupted node from the top on resume; tools run
in the next node, after every decision is in state.
"""

from __future__ import annotations

import operator
import uuid
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from afb_core.approval import Approver
from afb_core.cases import ScriptedTurn
from afb_core.port import AgentConfig, RunClock, finish
from afb_core.prompts import user_message
from afb_core.schema import AgentRun, ApprovalDecision, Ticket
from afb_core.tools import ToolGateway
from afb_impls._langchain_common import (
    ScriptedChatModel,
    chat_anthropic,
    last_stop_reason,
    lc_tools,
    refusal_error,
    system_message,
    usage_from,
)


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    decisions: Annotated[dict[str, dict[str, Any]], operator.or_]


class LangGraphAgent:
    name = "langgraph"

    def __init__(self, config: AgentConfig | None = None, model: BaseChatModel | None = None) -> None:
        self.config = config or AgentConfig()
        self._model = model if model is not None else chat_anthropic(self.config)

    def _graph(self, gw: ToolGateway) -> Any:
        llm = self._model.bind_tools(lc_tools(gw), strict=True, cache_control={"type": "ephemeral"})

        def agent(state: State) -> dict[str, Any]:
            return {"messages": [llm.invoke([system_message(), *state["messages"]])]}

        def approve(state: State) -> dict[str, Any]:
            last = state["messages"][-1]
            assert isinstance(last, AIMessage)
            decisions: dict[str, dict[str, Any]] = {}
            for tc in last.tool_calls:
                if gw.requires_approval(tc["name"]) and tc["id"] not in state["decisions"]:
                    # Pauses the graph here; on resume returns the reviewer's decision.
                    decisions[str(tc["id"])] = interrupt({"tool": tc["name"], "args": tc["args"]})
            return {"decisions": decisions}

        def tools(state: State) -> dict[str, Any]:
            last = state["messages"][-1]
            assert isinstance(last, AIMessage)
            out = []
            for tc in last.tool_calls:
                name, args, tid = tc["name"], dict(tc["args"]), str(tc["id"])
                decision = state["decisions"].get(tid)
                if decision is not None and not decision["approved"]:
                    text, status = gw.record_rejection(name, args, ApprovalDecision(**decision)), "error"
                else:
                    res = gw.call(name, args)
                    text, status = res.content, "error" if res.is_error else "success"
                out.append(ToolMessage(content=text, tool_call_id=tid, name=name, status=status))
            return {"messages": out}

        def route(state: State) -> str:
            last = state["messages"][-1]
            return "approve" if isinstance(last, AIMessage) and last.tool_calls else END

        g = StateGraph(State)
        g.add_node("agent", agent)
        g.add_node("approve", approve)
        g.add_node("tools", tools)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, ["approve", END])
        g.add_edge("approve", "tools")
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=InMemorySaver())

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw = ToolGateway(ticket, approver)
        clock = RunClock()
        graph = self._graph(gw)
        cfg: Any = {"configurable": {"thread_id": str(uuid.uuid4())},
                    "recursion_limit": 3 * self.config.max_turns + 1}
        payload: Any = {"messages": [HumanMessage(user_message(ticket))], "decisions": {}}
        error = None
        try:
            while True:
                pending = graph.invoke(payload, cfg, version="v2").interrupts
                if not pending:
                    break
                # The "human": answer every pending interrupt, keyed by interrupt id.
                payload = Command(resume={
                    i.id: gw.decide(i.value["tool"], dict(i.value["args"])).model_dump() for i in pending
                })
        except Exception as exc:  # noqa: BLE001 - a framework failure is a benchmark result, not a crash
            error = f"{type(exc).__name__}: {exc}"
        messages = graph.get_state(cfg).values.get("messages", [])
        stop = last_stop_reason(messages)
        return finish(self.name, gw, usage_from(messages), clock, self.config.model,
                      error=error or refusal_error(stop), stop_reason=stop)


def build(config: AgentConfig | None = None) -> LangGraphAgent:
    return LangGraphAgent(config)


def build_scripted(script: Sequence[ScriptedTurn], config: AgentConfig | None = None) -> LangGraphAgent:
    return LangGraphAgent(config, model=ScriptedChatModel(script=list(script)))
