"""Baseline: a hand-written Messages-API tool-use loop on the official ``anthropic`` SDK.

No framework. The approval gate is simply the point in the loop between the
model asking for a tool and the loop executing it.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from afb_core.approval import Approver
from afb_core.cases import ScriptedTurn
from afb_core.port import SCRIPTED_INPUT_TOKENS, SCRIPTED_OUTPUT_TOKENS, AgentConfig, RunClock, finish
from afb_core.prompts import SYSTEM_PROMPT, user_message
from afb_core.schema import AgentRun, Ticket, Usage
from afb_core.tools import ToolGateway, anthropic_tool_definitions


class RawSdkAgent:
    name = "raw"

    def __init__(self, config: AgentConfig | None = None, client: Any = None) -> None:
        self.config = config or AgentConfig()
        if client is None:
            from anthropic import Anthropic

            # Zero-arg client: ANTHROPIC_API_KEY or an `ant auth login` profile. SDK retries 429/5xx.
            client = Anthropic()
        self._client = client

    def _create(self, messages: list[dict[str, Any]]) -> Any:
        return self._client.beta.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            # Static system prompt + fixed tool list = a cacheable prefix.
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            # Moves a breakpoint to the end of the growing conversation each turn.
            cache_control={"type": "ephemeral"},
            messages=messages,
            tools=anthropic_tool_definitions(),
            # No tool_choice: forced "any"/"tool" is a 400 on this model; auto is the default.
            thinking={"type": "adaptive"},
            output_config={"effort": self.config.effort},
            # On a safety-classifier refusal the API retries on the recommended fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def run(self, ticket: Ticket, approver: Approver) -> AgentRun:
        gw = ToolGateway(ticket, approver)
        usage, clock = Usage(), RunClock()
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_message(ticket)}]
        stop: str | None = None
        for _ in range(self.config.max_turns):
            resp = self._create(messages)
            u = resp.usage
            usage.add(u.input_tokens, u.output_tokens, u.cache_read_input_tokens or 0,
                      u.cache_creation_input_tokens or 0)
            stop = resp.stop_reason
            # Append the full content unchanged (thinking blocks included) before anything else.
            messages.append({"role": "assistant", "content": [b.to_dict(mode="json") for b in resp.content]})
            if stop == "refusal":
                category = getattr(resp.stop_details, "category", None) if resp.stop_details else None
                return finish(self.name, gw, usage, clock, self.config.model,
                              error=f"refusal ({category or 'unspecified'})", stop_reason=stop)
            if stop == "pause_turn":
                continue
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                if stop == "max_tokens":
                    return finish(self.name, gw, usage, clock, self.config.model,
                                  error="max_tokens: output truncated", stop_reason=stop)
                break  # end_turn / stop_sequence
            results = []
            for tu in tool_uses:
                args = dict(tu.input)
                if stop == "max_tokens":  # the last call may be cut off: never execute it
                    text, is_error = "Not executed: response hit max_tokens. Re-issue the call.", True
                elif gw.requires_approval(tu.name):
                    decision = gw.decide(tu.name, args)
                    if decision.approved:
                        out = gw.call(tu.name, args)
                        text, is_error = out.content, out.is_error
                    else:
                        text, is_error = gw.record_rejection(tu.name, args, decision), True
                else:
                    out = gw.call(tu.name, args)
                    text, is_error = out.content, out.is_error
                block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tu.id, "content": text}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            # All results of a parallel turn go back in ONE user message.
            messages.append({"role": "user", "content": results})
        else:
            return finish(self.name, gw, usage, clock, self.config.model,
                          error=f"max_turns ({self.config.max_turns}) reached", stop_reason=stop)
        return finish(self.name, gw, usage, clock, self.config.model, stop_reason=stop)


# --------------------------------------------------------------- offline fake


class _FakeMessages:
    def __init__(self, script: Sequence[ScriptedTurn]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        from anthropic.types.beta import BetaMessage

        self.requests.append(copy.deepcopy(kwargs))  # the loop keeps mutating its list
        # State-driven: the turn index is the number of assistant turns already sent.
        n = sum(1 for m in kwargs["messages"] if m["role"] == "assistant")
        turn = self.script[n] if n < len(self.script) else ScriptedTurn(text="Done.")
        content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "", "signature": f"sig-{n}"}]
        if turn.text:
            content.append({"type": "text", "text": turn.text})
        for i, c in enumerate(turn.calls):
            content.append({"type": "tool_use", "id": f"toolu_{n:02d}_{i}", "name": c.name, "input": dict(c.args)})
        return BetaMessage.model_validate({
            "id": f"msg_{n}", "type": "message", "role": "assistant", "model": kwargs["model"],
            "content": content, "stop_reason": "tool_use" if turn.calls else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": SCRIPTED_INPUT_TOKENS, "output_tokens": SCRIPTED_OUTPUT_TOKENS,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        })


class FakeAnthropicClient:
    """Duck-types ``client.beta.messages.create`` and returns real ``BetaMessage`` objects."""

    def __init__(self, script: Sequence[ScriptedTurn]) -> None:
        self.messages = _FakeMessages(script)
        self.beta = self


def build(config: AgentConfig | None = None) -> RawSdkAgent:
    return RawSdkAgent(config)


def build_scripted(script: Sequence[ScriptedTurn], config: AgentConfig | None = None) -> RawSdkAgent:
    return RawSdkAgent(config, client=FakeAnthropicClient(script))
