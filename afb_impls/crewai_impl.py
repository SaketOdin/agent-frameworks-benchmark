"""CrewAI: one Agent, one Task, one Crew; approvals through a ``before_tool_call`` hook.

CrewAI has no pause/resume primitive for tool approval. Its documented approval
gate is a before-tool-call hook that returns ``False`` to block the call; the
hook runs synchronously inside the agent loop, so the "pause" is a blocking call
to the reviewer. Hooks are registered in a ``scoped_hooks()`` context (a
contextvar) rather than globally, so concurrent runs don't see each other's hooks.

The shared system prompt goes into the agent's backstory: CrewAI builds the real
system prompt itself from role / goal / backstory plus its own instructions.
"""

from __future__ import annotations

import json
import os

# CrewAI sends anonymous telemetry by default; the benchmark must not phone home.
for _flag, _value in (("CREWAI_DISABLE_TELEMETRY", "true"), ("CREWAI_TRACING_ENABLED", "false")):
    os.environ.setdefault(_flag, _value)

from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

from crewai import Agent, Crew, CrewOutput, Process, Task  # noqa: E402
from crewai.hooks.dispatch import InterceptionPoint, register_scoped, scoped_hooks  # noqa: E402
from crewai.hooks.tool_hooks import ToolCallHookContext  # noqa: E402
from crewai.llms.base_llm import BaseLLM  # noqa: E402
from crewai.llms.providers.anthropic.completion import AnthropicCompletion  # noqa: E402
from crewai.tools import BaseTool  # noqa: E402
from pydantic import BaseModel, ConfigDict  # noqa: E402

from afb_core.approval import Approver  # noqa: E402
from afb_core.cases import ScriptedTurn  # noqa: E402
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS, AgentConfig, RunClock, finish  # noqa: E402
from afb_core.prompts import SYSTEM_PROMPT, user_message  # noqa: E402
from afb_core.schema import AgentRun, Ticket, Usage  # noqa: E402
from afb_core.tools import TOOL_SPECS, ToolGateway  # noqa: E402


class ClaudeForCrew(AnthropicCompletion):
    """CrewAI's native Anthropic provider, plus the request fields it has no setting for.

    Its ``thinking`` field only accepts {"type": "enabled"|"disabled"} (no "adaptive"),
    and it has no effort / fallback settings, so they go in as ``extra_body``.
    temperature/top_p are only sent when set (both default to None here).
    """

    effort: str = "medium"

    def _prepare_completion_params(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        params = super()._prepare_completion_params(*args, **kwargs)
        for banned in ("temperature", "top_p", "top_k"):
            params.pop(banned, None)
        params["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
        params["extra_body"] = {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "fallbacks": "default",
        }
        return params


class GatewayTool(BaseTool):
    """A CrewAI tool whose body is the shared gateway call."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    gateway: Any = None

    def _run(self, **kwargs: Any) -> str:
        return str(self.gateway.call(self.name, kwargs).content)


def never_cache(_args: Any = None, _result: Any = None) -> bool:
    return False


def crew_tools(gw: ToolGateway) -> list[BaseTool]:
    # CrewAI caches tool results by (name, input) by default; every call must reach the gateway.
    return [GatewayTool(name=s.name, description=s.description, args_schema=s.args_model, gateway=gw,
                        cache_function=never_cache)
            for s in TOOL_SPECS]


class CrewAIAgent:
    name = "crewai"

    def __init__(self, config: AgentConfig | None = None, llm: BaseLLM | None = None) -> None:
        self.config = config or AgentConfig()
        self._llm = llm if llm is not None else ClaudeForCrew(
            model=self.config.model, max_tokens=self.config.max_tokens, effort=self.config.effort)

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw = ToolGateway(ticket, approver)
        clock = RunClock()

        def approval_gate(ctx: ToolCallHookContext) -> bool | None:
            if not gw.requires_approval(ctx.tool_name):
                return None
            args = dict(ctx.tool_input)
            decision = gw.decide(ctx.tool_name, args)
            if decision.approved:
                return None
            gw.record_rejection(ctx.tool_name, args, decision)
            return False  # CrewAI then tells the model "Tool execution blocked by hook"

        agent = Agent(
            role="Customer-support triage agent",
            goal="Triage the ticket correctly and safely, then call submit_triage.",
            backstory=SYSTEM_PROMPT,
            llm=self._llm,
            tools=crew_tools(gw),
            max_iter=self.config.max_turns,
            allow_delegation=False,
            cache=False,
            verbose=False,
        )
        task = Task(description=user_message(ticket), agent=agent,
                    expected_output="One line confirming that submit_triage was called.")
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, cache=False, verbose=False)
        usage, error = Usage(), None
        try:
            with scoped_hooks():
                register_scoped(InterceptionPoint.PRE_TOOL_CALL, approval_gate)
                out = crew.kickoff()
            assert isinstance(out, CrewOutput)  # stream=False (the default) returns CrewOutput
            tu = out.token_usage
            # CrewAI's prompt_tokens include cache reads and writes; split them back out.
            cached, created = tu.cached_prompt_tokens, tu.cache_creation_tokens
            usage = Usage(input_tokens=tu.prompt_tokens - cached - created, output_tokens=tu.completion_tokens,
                          cache_read_input_tokens=cached, cache_creation_input_tokens=created,
                          llm_calls=tu.successful_requests)
        except Exception as exc:  # noqa: BLE001 - a framework failure is a benchmark result, not a crash
            error = f"{type(exc).__name__}: {exc}"
        return finish(self.name, gw, usage, clock, self.config.model, error=error)


# --------------------------------------------------------------- offline fake


class ScriptedCrewLLM(BaseLLM):
    """A CrewAI LLM that replays a script as native (OpenAI-shaped) tool calls."""

    script: list[ScriptedTurn]
    requests: list[list[dict[str, Any]]] = []

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages: Any, tools: Any = None, callbacks: Any = None, available_functions: Any = None,
             from_task: Any = None, from_agent: Any = None, response_model: type[BaseModel] | None = None) -> Any:
        history = [messages] if isinstance(messages, str) else list(messages)
        self.requests.append([dict(m) if isinstance(m, dict) else {"content": m} for m in history])
        n = sum(1 for m in history if isinstance(m, dict) and m.get("role") == "assistant")
        turn = self.script[n] if n < len(self.script) else ScriptedTurn(text="Done.")
        self._track_token_usage_internal({"input_tokens": SCRIPTED_INPUT_TOKENS,
                                          "output_tokens": SCRIPTED_OUTPUT_TOKENS})
        if turn.calls:
            return [{"id": f"call_{n:02d}_{i}", "type": "function",
                     "function": {"name": c.name, "arguments": json.dumps(dict(c.args))}}
                    for i, c in enumerate(turn.calls)]
        return turn.text or ""


def build(config: AgentConfig | None = None) -> CrewAIAgent:
    return CrewAIAgent(config)


def build_scripted(script: Sequence[ScriptedTurn], config: AgentConfig | None = None) -> CrewAIAgent:
    return CrewAIAgent(config, llm=ScriptedCrewLLM(model="scripted", script=list(script)))
