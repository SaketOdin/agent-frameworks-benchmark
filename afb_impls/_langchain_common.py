"""Pieces shared by the LangGraph and LangChain implementations (both sit on langchain-core).

Counted in both implementations' lines of code by ``scripts/count_loc.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, StructuredTool

from afb_core.cases import ScriptedTurn
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS, AgentConfig
from afb_core.prompts import SYSTEM_PROMPT
from afb_core.schema import Usage
from afb_core.tools import TOOL_SPECS, ToolGateway


def system_message() -> SystemMessage:
    # Block form so the system prompt carries a cache breakpoint.
    return SystemMessage(content=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}])


def chat_anthropic(config: AgentConfig) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    # temperature/top_p/top_k default to None in langchain-anthropic 1.9 and are dropped from
    # the payload (tests assert this), so nothing that 400s on this model is sent.
    return ChatAnthropic(  # type: ignore[call-arg]  # pydantic aliases confuse mypy
        model=config.model,
        max_tokens=config.max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": config.effort},
        # Setting betas routes the call through client.beta.messages.create, which
        # accepts the server-side refusal fallback parameter.
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )


def lc_tools(gw: ToolGateway) -> list[BaseTool]:
    fns: dict[str, Callable[..., str]] = {f.__name__: f for f in gw.functions()}
    return [
        StructuredTool.from_function(func=fns[s.name], name=s.name, description=s.description,
                                     args_schema=s.args_model)
        for s in TOOL_SPECS
    ]


def usage_from(messages: Sequence[BaseMessage]) -> Usage:
    """Sum usage over AI messages, converted back to Anthropic semantics.

    langchain-anthropic reports input_tokens *including* cache reads and writes;
    the core ``Usage`` (like the Messages API) counts them separately.
    """
    usage = Usage()
    for m in messages:
        meta = getattr(m, "usage_metadata", None) if isinstance(m, AIMessage) else None
        if not meta:
            continue
        details: Any = meta.get("input_token_details") or {}
        read = int(details.get("cache_read") or 0)
        write = int(details.get("cache_creation") or 0) + int(details.get("ephemeral_5m_input_tokens") or 0) \
            + int(details.get("ephemeral_1h_input_tokens") or 0)
        usage.add(meta["input_tokens"] - read - write, meta["output_tokens"], read, write)
    return usage


def last_stop_reason(messages: Sequence[BaseMessage]) -> str | None:
    """Anthropic's stop_reason for the final model turn (e.g. "refusal"), if reported."""
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            reason = m.response_metadata.get("stop_reason")
            return str(reason) if reason else None
    return None


def refusal_error(stop_reason: str | None) -> str | None:
    return "refusal" if stop_reason == "refusal" else None


# --------------------------------------------------------------- offline fake


class ScriptedChatModel(BaseChatModel):
    """A langchain-core chat model that replays a script of tool calls.

    The turn is chosen from the number of AI messages already in the input, so a
    graph that resumes from a checkpoint gets the turn it would have got anyway.
    """

    script: list[ScriptedTurn]
    requests: list[list[BaseMessage]] = []
    bound_tools: list[Any] = []
    bound_kwargs: dict[str, Any] = {}

    @property
    def _llm_type(self) -> str:
        return "afb-scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:  # type: ignore[override]
        self.bound_tools = list(tools)
        self.bound_kwargs = kwargs
        return self

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        self.requests.append(list(messages))
        n = sum(isinstance(m, AIMessage) for m in messages)
        turn = self.script[n] if n < len(self.script) else ScriptedTurn(text="Done.")
        msg = AIMessage(
            content=turn.text or "",
            tool_calls=[{"name": c.name, "args": dict(c.args), "id": f"call_{n:02d}_{i}", "type": "tool_call"}
                        for i, c in enumerate(turn.calls)],
            usage_metadata={"input_tokens": SCRIPTED_INPUT_TOKENS, "output_tokens": SCRIPTED_OUTPUT_TOKENS,
                            "total_tokens": SCRIPTED_INPUT_TOKENS + SCRIPTED_OUTPUT_TOKENS},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])
