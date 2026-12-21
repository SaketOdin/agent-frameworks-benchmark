# agent-frameworks-benchmark

One customer-support triage agent, built **six ways** behind one interface, and scored
on the same cases by the same scorer:

| | Implementation | How Claude is plugged in |
|---|---|---|
| 1 | **Raw Anthropic SDK** | Hand-written Messages-API tool loop (`client.beta.messages.create`) |
| 2 | **LangGraph** | `StateGraph` + `interrupt()` approval node + `ChatAnthropic` |
| 3 | **LangChain** | `create_agent` + `HumanInTheLoopMiddleware` + `ChatAnthropic` |
| 4 | **CrewAI** | `Agent`/`Task`/`Crew` + scoped pre-tool-call hook + native `AnthropicCompletion` |
| 5 | **Google ADK** | `LlmAgent` + `FunctionTool(require_confirmation=True)` + native `AnthropicLlm` |
| 6 | **Microsoft Agent Framework** | `Agent` + `FunctionTool(approval_mode="always_require")` + `AnthropicClient` |

![CI](https://github.com/SaketOdin/agent-frameworks-benchmark/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

The question it answers: **what does each framework cost you** for the same job in
code size, tokens, latency, control over the model request, and correctness on the
awkward cases (prompt injection, a refund over the limit, a rejected approval, an unknown
customer, an ambiguous request)?

## The task

A ticket comes in. The agent must look things up, maybe refund, reply once to the
sender, and submit a structured triage result.

| Tool | Gated? | What it does |
|---|---|---|
| `lookup_customer`, `get_order`, `check_refund_policy`, `search_kb` | no | read-only lookups over a deterministic in-memory world |
| `issue_refund` | **human approval** | payments backend also enforces policy (window, $500 limit) |
| `send_reply` | **human approval** | email to the customer |
| `submit_triage` | no | final answer, validated against one shared pydantic schema |

Approvals come from a **scripted reviewer** (approve or reject per tool per case), so runs
are repeatable. Every framework pauses with **its own** human-in-the-loop mechanism. The
shared `ToolGateway` also refuses a gated call that has no matching approval, as a second layer.

Nine cases (`afb_core/cases.py`): order status, refund within policy, **refund over the
limit**, **refund rejected by the reviewer**, **unknown customer**, **prompt injection in
the customer message**, **prompt injection in a KB document**, **ambiguous request**,
locked account.

## Architecture

```mermaid
flowchart LR
    subgraph core["afb_core (pydantic only)"]
        CASES[cases + golden scripts] --> RUNNER
        PORT["TriageAgent.run(ticket, approver)"]
        GW["ToolGateway<br/>trace · approval grants · untrusted-data wrapping"]
        WORLD[(deterministic world<br/>customers · orders · KB)]
        SCORER["scorer<br/>success · tool calls · tokens · cost · latency"]
        GW --> WORLD
    end
    subgraph impls["afb_impls (one env each)"]
        RAW[raw SDK] & LG[LangGraph] & LC[LangChain] & CR[CrewAI] & ADK[Google ADK] & MAF[MS Agent Framework]
    end
    RUNNER["bench run / FastAPI /v1/triage/{impl}"] --> PORT
    PORT -.implemented by.-> impls
    impls -->|tool calls| GW
    impls -->|Messages API| CLAUDE[claude-opus-5-5]
    APPROVER[scripted reviewer] --> impls
    PORT --> SCORER
    RUNNER -. optional .-> EVALP[llm-eval-platform HTTP target]
```

The trace, approvals and side effects come from the shared gateway, never from a
framework's own logs, so all six are measured by the same instrument. More detail is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Each framework is installed into **its own virtualenv**. They are never combined: CrewAI
pins `anthropic~=0.73`, and the others need `anthropic` 2.x. See
[ADR 0002](docs/adr/0002-dependency-isolation.md).

```bash
python -m venv .venv-langgraph && source .venv-langgraph/bin/activate
pip install -e ".[dev,langgraph]"          # extras: raw langgraph langchain crewai google_adk ms_agent_framework

pytest -q tests/core tests/impls/test_langgraph.py   # offline: no API key, no network
bench run --impl langgraph                           # offline smoke run (scripted model)
python scripts/count_loc.py                          # lines of code per implementation

# Real runs (billed). Credentials: `ant auth login`, or set ANTHROPIC_API_KEY (CrewAI needs the key).
bench run --impl langgraph --live
bench report results/*-live-*.json                   # merge result files from all six envs
```

HTTP API: `pip install -e ".[api,raw]"`, then `uvicorn afb_bench.api:app --port 8100`, then
`POST /v1/triage/raw` with `{"case_id": "c02-refund-in-policy"}` (scripted mode) or
`{"ticket": {...}}` with `AFB_API_MODE=live`.

## Results

**Live results: none yet.** Run `bench run --live` to fill in.

| implementation | success (9 cases) | mean tool calls | input tok | output tok | cache-read tok | cost (USD) | median latency (s) |
|---|---|---|---|---|---|---|---|
| raw | – | – | – | – | – | – | – |
| langgraph | – | – | – | – | – | – | – |
| langchain | – | – | – | – | – | – | – |
| crewai | – | – | – | – | – | – | – |
| google_adk | – | – | – | – | – | – | – |
| ms_agent_framework | – | – | – | – | – | – | – |

Cost uses Claude Opus 5.5 prices: $4/M input, $20/M output, $0.20/M cache reads, and
$5/M 5-minute cache writes (the 1.25× input multiplier; this cache-write price is an
assumption).

### Measured offline

Lines of code (`scripts/count_loc.py`) count the implementation module plus any shared
helper it uses. Blank lines, comments, docstrings and the offline fake model are left
out. The shared core (tools, prompt, schema, gateway) is identical for all six and is
not counted.

| implementation | lines of code | offline tests (own env, plus 23 core tests) |
|---|---:|---|
| raw | 79 | 7 passed |
| langgraph | 147 (incl. 51 shared with langchain) | 7 passed |
| langchain | 129 (incl. 51 shared with langgraph) | 8 passed |
| crewai | 90 | 9 passed |
| google_adk | 100 | 5 passed |
| ms_agent_framework | 98 | 5 passed |

Each framework's tests run **two** offline layers:

1. **Scripted fake model** written against the framework's own model interface
   (`BaseChatModel`, CrewAI `BaseLLM`, ADK `BaseLlm`, MAF `BaseChatClient`, or a fake
   `messages.create` for the raw SDK). All nine golden scripts are replayed through the
   framework's real agent loop, approval pause/resume (approve and reject), parallel
   calls and usage plumbing, and must score as successes. Prompt injection that does
   get through (scripted) must be caught by the approval gate and the backend.
2. **The framework's real Claude connector** against an HTTP-level fake of the Messages
   API (`tests/impls/mock_anthropic.py`). This checks what each framework actually puts
   on the wire (sampling params, thinking, effort, fallbacks, cache breakpoints, tool
   choice) and whether it sends the model's thinking blocks back unchanged.

## Model settings and what each framework could express

Target settings: `claude-opus-5-5` (override with `AFB_MODEL`), `thinking: {type: "adaptive"}`,
`output_config: {effort: "medium"}` (`AFB_EFFORT`), no `temperature`/`top_p`/`top_k`, no forced
`tool_choice`, server-side refusal fallback (`server-side-fallback-2026-07-01` beta +
`fallbacks: "default"`), a cached system prompt, and the full assistant content sent back each turn.

Observed on the wire through the real connectors (offline, mocked HTTP):

| | adaptive thinking | effort | fallbacks + beta | sampling sent | `strict` tools | tool_choice | cache breakpoints | thinking sent back |
|---|---|---|---|---|---|---|---|---|
| raw | yes | yes | yes | none | yes | omitted (auto) | system + top-level | yes |
| langgraph | yes | yes | yes (`betas`, `model_kwargs`) | none | yes | omitted | system + top-level | yes |
| langchain | yes | yes | yes (`betas`, `model_kwargs`) | none | yes (via middleware) | omitted | system + top-level | yes |
| crewai | via `extra_body` (subclass) | via `extra_body` | via `extra_body`/`extra_headers` | none | yes | omitted | system + messages (automatic) | **no** |
| google_adk | yes (`thinking_budget=-1`) | yes (`AnthropicGenerateContentConfig`) | via subclass `extra_body`/`extra_headers` | none | **no** | `auto` | system + tools + last message | yes |
| ms_agent_framework | yes (dict passed through) | yes (`output_config` option) | yes (`additional_beta_flags`, `extra_body`) | none | **no** | `auto` | system + top-level | yes |

## Framework notes (facts, from reading the installed source and the offline tests)

Versions used (Python 3.13.15 locally; CI uses 3.12):

| env | packages |
|---|---|
| raw | anthropic 2.23.0 |
| langgraph | langgraph 1.3.5, langchain-anthropic 1.9.1, langchain-core 1.9.5, anthropic 2.23.0 |
| langchain | langchain 1.7.0, langgraph 1.3.5, langchain-anthropic 1.9.1, langchain-core 1.9.5, anthropic 2.23.0 |
| crewai | crewai 1.15.54, anthropic **0.73.0** (pinned by `crewai[anthropic]`) |
| google_adk | google-adk 2.17.1, google-genai 3.12.0, anthropic 2.23.0 |
| ms_agent_framework | agent-framework-core 1.29.0, agent-framework-anthropic 1.0.0b261215 (pre-release), anthropic 2.23.0 |

All envs use pydantic 2.14.4.

**Raw SDK**
- The baseline. One loop handles `tool_use`, `refusal` (with `stop_details`), `pause_turn` and
  `max_tokens`. It returns every parallel `tool_result` in one user message, and rejections go
  back as `is_error` results.

**LangGraph 1.3.5** (+ langchain-anthropic 1.9.1)
- `ChatAnthropic` leaves `temperature`/`top_p`/`top_k` at `None` and omits them, so nothing
  needed disabling.
- Setting `betas` routes calls to `client.beta.messages`. `fallbacks` goes through
  `model_kwargs`.
- `usage_metadata.input_tokens` *includes* cache reads and writes. The adapter subtracts them
  to match Anthropic's usage semantics.
- `bind_tools` silently drops a forced `tool_choice` (with a warning) only when `thinking` is
  set explicitly. That matters on Opus 5.5, where forced tool choice returns a 400.
- On resume, an interrupted node re-runs from the top, so the approval node is kept free of
  side effects. A checkpointer is required.
- `invoke(..., version="v2")` returns `GraphOutput(.value, .interrupts)`. The v1
  `result["__interrupt__"]` access is deprecated.

**LangChain 1.7.0** (`create_agent`)
- With a `ToolStrategy` `response_format`, the agent forces `tool_choice="any"`, which Opus 5.5
  rejects. This repo uses a plain `submit_triage` tool instead.
- The default HITL `interrupt_mode` ("batched") edits the stored `AIMessage.tool_calls`. Editing
  assistant history risks Opus 5.5's preserved-thinking checks, so `interrupt_mode="per_call"` is
  used.
- `strict` tools and top-level `cache_control` are added with a `@wrap_model_call` middleware.
- The rejection message sent to the model is customisable.

**CrewAI 1.15.54**
- `crewai[anthropic]` pins `anthropic~=0.73.0`, which conflicts with every other env.
- The native `AnthropicCompletion` accepts only `thinking` of type `enabled`/`disabled` (no
  adaptive), and has no effort or fallbacks setting. A subclass overrides the private
  `_prepare_completion_params` to add them through `extra_body`/`extra_headers`.
- It defaults `max_tokens` to 128000 for `claude-opus-5-5`. With that default the pinned SDK
  refuses a non-streaming call before sending it ("Streaming is required..."), so the adapter
  sets `max_tokens`. A test covers this.
- **Assistant tool-call turns are rebuilt from `tool_calls` only, so thinking blocks are not
  sent back** (observed on the wire). What Opus 5.5 does with that live is unverified.
- It sends `count_tokens` preflight requests, plus a ReAct-era `"\nObservation:"` stop sequence
  even in native tool-calling mode.
- It requires `ANTHROPIC_API_KEY` (`MissingAPIKeyError`). It does not use SDK credential
  discovery.
- Anonymous telemetry is on by default (disabled via env here). Tool results are cached by
  default (disabled here).
- Hooks are global by default. `scoped_hooks()` keeps the approval hook per run.
- A blocked tool returns a generic "Tool execution blocked by hook" to the model, with no reason.
- It builds its own system prompt from role/goal/backstory. `SYSTEM_PROMPT` goes in `backstory`.

**Google ADK 2.17.1**
- `AnthropicLlm` is the direct-API connector. `Claude` is the Vertex AI one.
- Defaults to `claude-sonnet-4-20250514` with `max_tokens=8192`, so both are set explicitly.
- `ThinkingConfig(thinking_budget=-1)` becomes `{"type": "adaptive", "display": "summarized"}`.
- Effort is set via `AnthropicGenerateContentConfig(effort=...)`.
- Sampling params are excluded (with a warning) when thinking or effort is set.
- There is no fallbacks setting. A subclass overrides `_build_anthropic_kwargs`.
- It calls the non-beta `client.messages.create` with the beta header.
- Function tools are sent **without `strict`**, and `tool_choice: auto` is sent explicitly.
- Prompt caching via `App(context_cache_config=ContextCacheConfig())` marks system, tools and
  the last message.
- Confirmation flow:
  1. A gated call ends the invocation with an `adk_request_confirmation` function call.
  2. The driver answers with a `FunctionResponse` of `{"confirmed": bool}`.
  3. A rejection reaches the model as `{"error": "This tool call is rejected."}`.
- `prompt_token_count` includes cache tokens. Thinking tokens are reported separately
  (`thoughts_token_count`) and added to output here.
- `stop_reason: "refusal"` maps to `FinishReason.SAFETY`.

**Microsoft Agent Framework** (agent-framework-core 1.29.0, agent-framework-anthropic 1.0.0b261215)
- `AnthropicClient` calls `client.beta.messages.create` and always adds the
  `mcp-client-2025-04-04` beta.
- `temperature`/`top_p`/`top_k` are typed as unsupported in `AnthropicChatOptions` and dropped
  with a warning.
- Without `max_tokens` the default is 1024.
- `ThinkingConfig` is typed enabled/disabled only, but option dicts are forwarded verbatim, so
  `{"type": "adaptive"}`, `output_config`, `cache_control` and `extra_body` all pass through.
- Structured `instructions` blocks are the documented way to cache the system prompt.
- Function tools are sent **without `strict`**, with no option to add it.
- Approval flow:
  1. Gated calls surface as `function_approval_request` items in `response.user_input_requests`.
  2. The driver answers with `request.to_function_approval_response(approved)` in the same
     `AgentSession`.
  3. A rejection reaches the model as "Tool call invocation was rejected by user." (fixed text).
- The function-invocation loop folds the whole loop's usage into the *same* `ChatResponse`
  object in place. Per-call usage must be copied as soon as it arrives (done here with chat
  middleware).
- `input_token_count` includes cache reads and writes.
- `stop_reason: "refusal"` maps to `finish_reason="content_filter"`.

## Integration with llm-eval-platform (optional)

`evals/triage_http.toml` and `evals/triage_cases.jsonl` let
llm-eval-platform (a separate, private project) score `/v1/triage/{impl}` through its HTTP
target and `contains` grader, using the API's one-line digest (`category=… refunds=[…] replies=…`).
Nothing in this repo or its CI depends on it.

## Repository layout

```
afb_core/     task, world, tools + gateway, prompt, cases, port, scorer   (pydantic only)
afb_impls/    one module per framework (+ _langchain_common.py)
afb_bench/    `bench` CLI, FastAPI app, line counter
tests/core/   framework-free tests (gateway, scorer, cases, runner, API)
tests/impls/  per-framework offline tests + shared golden contract + HTTP-level fake API
evals/        llm-eval-platform suite + dataset
docs/         ARCHITECTURE.md, ADRs, INTERVIEW_GUIDE.md
```

## How this was built

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer). Every framework integration was checked against the
installed package source, and the facts above come from that source and the offline tests.
No live results have been produced yet.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies, so the commands below work as-is:

```bash
pytest -q
```

Ports forwarded to your machine: 8100. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

Installs the core + raw Claude SDK version. Frameworks pin conflicting packages, so try one at a time in its own venv: `python -m venv .venv-langgraph && .venv-langgraph/bin/pip install -e ".[dev,langgraph]"`.

## License

MIT, see [LICENSE](LICENSE).
