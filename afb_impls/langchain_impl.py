"""LangChain v1: ``create_agent`` + ``HumanInTheLoopMiddleware``.

The prebuilt agent loop (it compiles to a LangGraph graph) with the approval
policy declared per tool. ``interrupt_mode="per_call"`` raises one interrupt per
gated tool call as that call starts; the default ``"batched"`` mode instead
rewrites the stored AIMessage's ``tool_calls`` to the approved subset, an edit of
assistant history we avoid with a model whose thinking blocks are bound to the
conversation. A rejected call is never executed; the middleware returns an
error ToolMessage to the model instead.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelRequest, ModelResponse, wrap_model_call
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from afb_core.approval import Approver
from afb_core.cases import ScriptedTurn
from afb_core.port import AgentConfig, RunClock, finish
from afb_core.prompts import user_message
from afb_core.schema import AgentRun, Ticket
from afb_core.tools import APPROVAL_TOOLS, ToolGateway
from afb_impls._langchain_common import (
    ScriptedChatModel,
    chat_anthropic,
    last_stop_reason,
    lc_tools,
    refusal_error,
    system_message,
    usage_from,
)


@wrap_model_call
def anthropic_settings(request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    """Strict tool schemas + a moving cache breakpoint: bind_tools kwargs create_agent has no parameter for."""
    settings = {**request.model_settings, "strict": True, "cache_control": {"type": "ephemeral"}}
    return handler(request.override(model_settings=settings))


class LangChainAgent:
    name = "langchain"

    def __init__(self, config: AgentConfig | None = None, model: BaseChatModel | None = None) -> None:
        self.config = config or AgentConfig()
        self._model = model if model is not None else chat_anthropic(self.config)

    def _agent(self, gw: ToolGateway) -> Any:
        return create_agent(
            self._model,
            tools=lc_tools(gw),
            system_prompt=system_message(),
            middleware=[
                anthropic_settings,
                HumanInTheLoopMiddleware(
                    interrupt_on={t: {"allowed_decisions": ["approve", "reject"]} for t in sorted(APPROVAL_TOOLS)},
                    interrupt_mode="per_call",
                ),
            ],
            checkpointer=InMemorySaver(),
        )

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw = ToolGateway(ticket, approver)
        clock = RunClock()
        agent = self._agent(gw)
        cfg: Any = {"configurable": {"thread_id": str(uuid.uuid4())},
                    "recursion_limit": 2 * self.config.max_turns + 1}
        payload: Any = {"messages": [HumanMessage(user_message(ticket))]}
        error = None
        try:
            while True:
                pending = agent.invoke(payload, cfg, version="v2").interrupts
                if not pending:
                    break
                answers: dict[str, dict[str, Any]] = {}
                for i in pending:
                    name, args = i.value["name"], dict(i.value["args"])
                    decision = gw.decide(name, args)
                    if decision.approved:
                        answers[i.id] = {"type": "approve"}
                    else:
                        # The middleware skips the tool; log the rejection in the shared trace.
                        answers[i.id] = {"type": "reject", "message": gw.record_rejection(name, args, decision)}
                payload = Command(resume=answers)
        except Exception as exc:  # noqa: BLE001 - a framework failure is a benchmark result, not a crash
            error = f"{type(exc).__name__}: {exc}"
        messages = agent.get_state(cfg).values.get("messages", [])
        stop = last_stop_reason(messages)
        return finish(self.name, gw, usage_from(messages), clock, self.config.model,
                      error=error or refusal_error(stop), stop_reason=stop)


def build(config: AgentConfig | None = None) -> LangChainAgent:
    return LangChainAgent(config)


def build_scripted(script: Sequence[ScriptedTurn], config: AgentConfig | None = None) -> LangChainAgent:
    return LangChainAgent(config, model=ScriptedChatModel(script=list(script)))
