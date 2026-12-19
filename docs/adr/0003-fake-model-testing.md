# ADR 0003: Offline tests with scripted fake models

**Status:** Accepted

## Context
CI has no API key and must not spend money. Mocking the frameworks themselves would test
nothing; the risky parts are exactly the framework code paths: tool registration, parallel
calls, approval pause/resume, rejection handling, and usage accounting. We also need to
know what each framework actually sends to Claude, because several cannot express the
target settings natively.

## Decision
Two offline layers per framework:

1. **Scripted model behind the framework's own model interface.** Each case has a golden
   script (the tool calls a correct agent could make). A fake model replays it through the
   framework's real agent loop: LangChain `BaseChatModel`, CrewAI `BaseLLM`, ADK `BaseLlm`,
   MAF `BaseChatClient` with the real function-invocation layer, and a fake
   `messages.create` returning real `BetaMessage` objects for the raw SDK. The turn is chosen
   by counting assistant turns in the history the framework sends, so the fake also proves
   that the framework carries history forward. The shared `tests/impls/golden.py` contract
   requires every case to score as a success, the trace to match the script, the reviewer
   to see every gated call, and usage to be exact.
2. **The real connector over a fake HTTP API.** `tests/impls/mock_anthropic.py` serves
   Messages-API JSON (with signed thinking blocks) through the SDK's own HTTP transport.
   Tests assert on the request bodies: no sampling params, adaptive thinking, effort,
   fallbacks plus beta header, cache breakpoints, no forced `tool_choice`, and whether
   thinking blocks are sent back unchanged.

## Consequences
* (+) Every framework's wiring is exercised in CI with no key and no network.
* (+) Connector behaviour that matters on Opus 5.5 is pinned by tests: CrewAI dropping
  thinking blocks, ADK and MAF sending no `strict`, and CrewAI's default `max_tokens`
  breaking non-streaming calls.
* (−) Offline runs say nothing about model quality, cost or latency. The runner labels
  offline tables as synthetic, and the README results table stays empty until `--live`
  runs exist.
* (−) Golden scripts encode one correct path. Live scoring checks outcomes, not paths.
