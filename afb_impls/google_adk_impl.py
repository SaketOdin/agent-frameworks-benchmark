"""Google Agent Development Kit (ADK): ``LlmAgent`` + ``FunctionTool(require_confirmation=True)``.

Claude is plugged in through ADK's native ``AnthropicLlm`` (direct Anthropic API;
``Claude`` is the Vertex AI variant). A gated tool call makes ADK emit an
``adk_request_confirmation`` function call and end the invocation; the driver
answers it with a ``FunctionResponse`` carrying ``{"confirmed": bool}`` in the
same session, and ADK then runs (or refuses) the original call.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App
from google.adk.models.anthropic_llm import AnthropicGenerateContentConfig, AnthropicLlm
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from afb_core.approval import Approver
from afb_core.cases import ScriptedTurn
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS, AgentConfig, RunClock, finish
from afb_core.prompts import SYSTEM_PROMPT, user_message
from afb_core.schema import AgentRun, Ticket, Usage
from afb_core.tools import ToolGateway

CONFIRMATION_CALL = "adk_request_confirmation"


class ClaudeForAdk(AnthropicLlm):
    """ADK's native Anthropic model plus the refusal fallback it has no setting for."""

    def _build_anthropic_kwargs(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        params = super()._build_anthropic_kwargs(*args, **kwargs)
        extra = {k: v for k, v in (params.get("extra_body") or {}).items() if k not in ("temperature", "top_p",
                                                                                      "top_k")}
        params["extra_body"] = {**extra, "fallbacks": "default"}
        params["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
        return params


def adk_tools(gw: ToolGateway) -> list[FunctionTool]:
    return [FunctionTool(fn, require_confirmation=gw.requires_approval(fn.__name__)) for fn in gw.functions()]


def _usage(events: Sequence[Any]) -> Usage:
    """ADK reports prompt tokens *including* cache reads/writes and output *excluding* thinking."""
    usage = Usage()
    for e in events:
        m = e.usage_metadata
        if m is None or e.partial:
            continue
        read = m.cached_content_token_count or 0
        write = getattr(e, "cache_creation_token_count", None) or 0
        usage.add((m.prompt_token_count or 0) - read - write,
                  (m.candidates_token_count or 0) + (m.thoughts_token_count or 0), read, write)
    return usage


class GoogleAdkAgent:
    name = "google_adk"

    def __init__(self, config: AgentConfig | None = None, model: BaseLlm | None = None) -> None:
        self.config = config or AgentConfig()
        self._model = model if model is not None else ClaudeForAdk(model=self.config.model,
                                                                   max_tokens=self.config.max_tokens)

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        return asyncio.run(self._run(ticket, approver))

    async def _run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw = ToolGateway(ticket, approver)
        clock = RunClock()
        agent = LlmAgent(
            name="triage_agent",
            model=self._model,
            # static_instruction is sent verbatim (``instruction`` would template {placeholders}).
            static_instruction=SYSTEM_PROMPT,
            tools=list(adk_tools(gw)),
            generate_content_config=AnthropicGenerateContentConfig(
                effort=self.config.effort,  # type: ignore[arg-type]
                # thinking_budget=-1 ("automatic") is ADK's spelling of adaptive thinking.
                thinking_config=types.ThinkingConfig(thinking_budget=-1),
            ),
        )
        # context_cache_config makes AnthropicLlm add cache breakpoints (system, tools, history).
        app = App(name="afb", root_agent=agent, context_cache_config=ContextCacheConfig())
        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(app_name="afb", user_id="bench")
        events: list[Any] = []
        message = types.Content(role="user", parts=[types.Part(text=user_message(ticket))])
        error: str | None = None
        try:
            for _ in range(self.config.max_turns):
                pending: list[types.FunctionCall] = []
                async for event in runner.run_async(user_id="bench", session_id=session.id, new_message=message):
                    events.append(event)
                    if event.error_code:
                        error = f"{event.error_code}: {event.error_message}"
                    for call in event.get_function_calls():
                        if call.name == CONFIRMATION_CALL and call.id in (event.long_running_tool_ids or set()):
                            pending.append(call)
                if not pending:
                    break
                # The invocation stopped to ask a human. Answer every request, then continue.
                parts = []
                for call in pending:
                    original = (call.args or {})["originalFunctionCall"]
                    name, args = original["name"], dict(original.get("args") or {})
                    decision = gw.decide(name, args)
                    if not decision.approved:
                        gw.record_rejection(name, args, decision)
                    parts.append(types.Part(function_response=types.FunctionResponse(
                        id=call.id, name=CONFIRMATION_CALL, response={"confirmed": decision.approved})))
                message = types.Content(role="user", parts=parts)
        except Exception as exc:  # noqa: BLE001 - a framework failure is a benchmark result, not a crash
            error = f"{type(exc).__name__}: {exc}"
        finally:
            await runner.close()
        stop = "refusal" if any(e.finish_reason == types.FinishReason.SAFETY for e in events) else None
        if stop and error is None:
            error = "refusal"
        return finish(self.name, gw, _usage(events), clock, self.config.model, error=error, stop_reason=stop)


# --------------------------------------------------------------- offline fake


class ScriptedAdkLlm(BaseLlm):
    """An ADK model that replays a script as Gemini-style function calls."""

    script: list[ScriptedTurn]
    requests: list[LlmRequest] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False
                                     ) -> AsyncGenerator[LlmResponse, None]:
        self.requests.append(llm_request.model_copy(deep=True))
        n = sum(1 for c in llm_request.contents if c.role == "model")
        turn = self.script[n] if n < len(self.script) else ScriptedTurn(text="Done.")
        parts = [types.Part(text=turn.text)] if turn.text else []
        parts += [types.Part(function_call=types.FunctionCall(id=f"call_{n:02d}_{i}", name=c.name, args=dict(c.args)))
                  for i, c in enumerate(turn.calls)]
        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=SCRIPTED_INPUT_TOKENS, candidates_token_count=SCRIPTED_OUTPUT_TOKENS,
                total_token_count=SCRIPTED_INPUT_TOKENS + SCRIPTED_OUTPUT_TOKENS),
        )


def build(config: AgentConfig | None = None) -> GoogleAdkAgent:
    return GoogleAdkAgent(config)


def build_scripted(script: Sequence[ScriptedTurn], config: AgentConfig | None = None) -> GoogleAdkAgent:
    return GoogleAdkAgent(config, model=ScriptedAdkLlm(model=f"scripted-{uuid.uuid4().hex[:6]}",
                                                       script=list(script)))
