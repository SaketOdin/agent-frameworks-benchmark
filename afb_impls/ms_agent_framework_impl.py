"""Microsoft Agent Framework: ``Agent`` + ``FunctionTool(approval_mode="always_require")``.

Claude is plugged in through ``agent_framework_anthropic.AnthropicClient`` (it calls
``client.beta.messages.create``). A gated tool call ends the run with a
``function_approval_request`` in ``response.user_input_requests``; the driver answers
each with ``request.to_function_approval_response(approved)`` in the same
``AgentSession`` and the framework then runs (or refuses) the call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from agent_framework import (
    Agent,
    BaseChatClient,
    ChatContext,
    ChatMiddlewareLayer,
    ChatResponse,
    Content,
    FunctionInvocationLayer,
    FunctionTool,
    Message,
    chat_middleware,
)
from agent_framework_anthropic import AnthropicClient

from afb_core.approval import Approver
from afb_core.cases import ScriptedTurn
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS, AgentConfig, RunClock, finish
from afb_core.prompts import SYSTEM_PROMPT, user_message
from afb_core.schema import AgentRun, Ticket, Usage
from afb_core.tools import SPECS_BY_NAME, ToolGateway

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def maf_tools(gw: ToolGateway) -> list[FunctionTool]:
    specs = SPECS_BY_NAME

    return [
        FunctionTool(
            name=fn.__name__,
            description=specs[fn.__name__].description,
            func=fn,
            input_model=specs[fn.__name__].args_model,
            approval_mode="always_require" if gw.requires_approval(fn.__name__) else "never_require",
        )
        for fn in gw.functions()
    ]


def chat_options(config: AgentConfig) -> dict[str, Any]:
    """Request options. Unknown keys are forwarded to ``beta.messages.create`` as-is."""
    return {
        "model": config.model,
        "max_tokens": config.max_tokens,
        # Structured system blocks are the documented way to attach cache_control.
        "instructions": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        # ThinkingConfig is typed enabled/disabled only, but the dict is forwarded verbatim.
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": config.effort},
        "cache_control": {"type": "ephemeral"},  # top-level automatic caching of the growing history
        "additional_beta_flags": [FALLBACK_BETA],
        "extra_body": {"fallbacks": "default"},
    }


def _usage(responses: Sequence[Mapping[str, Any]]) -> Usage:
    """One entry per model call. MAF's input_token_count *includes* cache reads/writes; split them out."""
    usage = Usage()
    for d in responses:
        read = d.get("cache_read_input_token_count") or 0
        write = d.get("cache_creation_input_token_count") or 0
        usage.add((d.get("input_token_count") or 0) - read - write, d.get("output_token_count") or 0, read, write)
    return usage


class MsAgentFrameworkAgent:
    name = "ms_agent_framework"

    def __init__(self, config: AgentConfig | None = None, client: Any = None) -> None:
        self.config = config or AgentConfig()
        self._client = client if client is not None else AnthropicClient(model=self.config.model)

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        return asyncio.run(self._run(ticket, approver))

    async def _run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw = ToolGateway(ticket, approver)
        clock = RunClock()
        # Per-model-call usage, snapshotted by chat middleware. It must be copied at once: the function-invocation
        # loop later folds the whole loop's usage into the same ChatResponse object in place.
        responses: list[dict[str, Any]] = []

        @chat_middleware
        async def record_calls(context: ChatContext, call_next: Any) -> None:
            await call_next()
            if isinstance(context.result, ChatResponse):
                responses.append(dict(context.result.usage_details or {}))

        agent = Agent(client=self._client, name="triage_agent", tools=maf_tools(gw), middleware=[record_calls],
                      default_options=chat_options(self.config))
        session = agent.create_session()
        error: str | None = None
        stop: str | None = None
        message: Any = user_message(ticket)
        try:
            for _ in range(self.config.max_turns):
                response = await agent.run(message, session=session)
                if response.finish_reason == "content_filter":
                    stop, error = "refusal", "refusal"
                    break
                requests = [r for r in response.user_input_requests if r.type == "function_approval_request"]
                if not requests:
                    break
                answers = []
                for req in requests:
                    call = req.function_call
                    assert call is not None and call.name is not None  # always set on approval requests
                    args = dict(call.parse_arguments() or {})
                    decision = gw.decide(call.name, args)
                    if not decision.approved:
                        # MAF tells the model only "Tool call invocation was rejected by user."
                        gw.record_rejection(call.name, args, decision)
                    answers.append(req.to_function_approval_response(approved=decision.approved))
                message = Message(role="user", contents=answers)
        except Exception as exc:  # noqa: BLE001 - a framework failure is a benchmark result, not a crash
            error = f"{type(exc).__name__}: {exc}"
        return finish(self.name, gw, _usage(responses), clock, self.config.model, error=error, stop_reason=stop)


# --------------------------------------------------------------- offline fake


class ScriptedChatClient(FunctionInvocationLayer[Any], ChatMiddlewareLayer[Any], BaseChatClient[Any]):
    """A MAF chat client (with the real function-invocation/approval layer) that replays a script."""

    def __init__(self, script: Sequence[ScriptedTurn]) -> None:
        super().__init__()
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def _inner_get_response(self, *, messages: Sequence[Message], stream: bool, options: Mapping[str, Any],
                            **kwargs: Any) -> Any:
        if stream:
            raise NotImplementedError("scripted client is non-streaming")
        return self._respond(messages, options)

    async def _respond(self, messages: Sequence[Message], options: Mapping[str, Any]) -> ChatResponse:
        self.requests.append({"messages": list(messages), "options": dict(options)})
        n = sum(1 for m in messages if m.role == "assistant" and any(c.type == "function_call" for c in m.contents))
        turn = self.script[n] if n < len(self.script) else ScriptedTurn(text="Done.")
        contents = [Content.from_text(turn.text)] if turn.text else []
        contents += [Content.from_function_call(f"call_{n:02d}_{i}", c.name, arguments=dict(c.args))
                     for i, c in enumerate(turn.calls)]
        return ChatResponse(
            messages=[Message(role="assistant", contents=contents)],
            response_id=f"resp_{n}",
            finish_reason="tool_calls" if turn.calls else "stop",
            usage_details={"input_token_count": SCRIPTED_INPUT_TOKENS, "output_token_count": SCRIPTED_OUTPUT_TOKENS},
        )


def build(config: AgentConfig | None = None) -> MsAgentFrameworkAgent:
    return MsAgentFrameworkAgent(config)


def build_scripted(script: Sequence[ScriptedTurn], config: AgentConfig | None = None) -> MsAgentFrameworkAgent:
    return MsAgentFrameworkAgent(config, client=ScriptedChatClient(script))

