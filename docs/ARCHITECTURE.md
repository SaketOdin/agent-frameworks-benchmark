# Architecture

## Goal

Compare agent frameworks on one realistic job without letting the comparison drift:
same task, same tools, same prompt, same cases, same reviewer, same scorer. Only the
orchestration layer changes.

## Layers

```mermaid
flowchart TB
    subgraph core["afb_core: framework-free, pydantic only"]
        schema["schema.py<br/>Ticket · TriageSubmission · TriageResult · AgentRun · Usage"]
        world["world.py<br/>customers, orders, KB; refund policy enforced by the 'backend'"]
        tools["tools.py<br/>ToolSpec + arg models · ToolGateway · make_functions()"]
        prompts["prompts.py<br/>system prompt · untrusted-data wrapping"]
        cases["cases.py<br/>9 cases: ticket, expectations, reviewer verdicts, golden script"]
        port["port.py<br/>TriageAgent protocol · AgentConfig · finish()"]
        scorer["scorer.py<br/>per-case checks · cost · summary"]
    end
    subgraph impls["afb_impls: one module per framework, one virtualenv each"]
        raw & langgraph & langchain & crewai & adk[google_adk] & maf[ms_agent_framework]
    end
    subgraph bench["afb_bench"]
        cli["cli.py: bench run / report / envs / loc"]
        api["api.py: POST /v1/triage/{impl}"]
        loc["loc.py: lines of code"]
    end
    impls --> port
    impls --> tools
    bench --> impls
    bench --> scorer
```

## One port

```python
class TriageAgent(Protocol):
    name: str
    def run(self, ticket: Ticket, approver: Approver) -> AgentRun: ...
```

`AgentRun` holds the validated `TriageResult` (or `None`), the tool-call trace, every
approval request, normalised token usage, latency, model, stop reason and error.
Every module exposes `build(config)` (real Claude) and `build_scripted(script)` (offline
fake model).

## The gateway is the instrument

Each framework registers the *same* functions (`ToolGateway.functions()`): typed
closures with Google-style docstrings, which every framework turns into a tool schema
from the signature. `submit_triage` is one of them. Behind them, the gateway:

* validates arguments against the pydantic arg model, and returns errors as text,
* records every call into the trace (name, args, output, error, approval state),
* for gated tools, consumes a **one-shot approval grant** keyed by tool + normalised args
  (so `49` and `49.0` match). A gated call with no grant is refused and logged as
  `approval="missing"`. This is defence in depth beneath each framework's own HITL,
* wraps KB text as `<kb_document trust="untrusted">` with escaping,
* builds `TriageResult.actions_taken` from what actually happened in the world.

The frameworks' own HITL mechanisms call `gw.decide(tool, args)` when they pause. The
decision is the scripted reviewer's, recorded in `approvals_requested`. Rejections are
recorded in the trace with `gw.record_rejection`, because the framework then skips the call.

## Approval flow per framework

| Framework | Pause | Resume |
|---|---|---|
| raw | loop stops before executing a gated `tool_use` | `tool_result` (or `is_error` rejection) |
| LangGraph | `interrupt()` in an `approve` node before `tools` | `Command(resume={interrupt_id: decision})` |
| LangChain | `HumanInTheLoopMiddleware(interrupt_mode="per_call")` | `Command(resume={id: {"type": "approve"/"reject"}})` |
| CrewAI | scoped `PRE_TOOL_CALL` hook returns `False` to block | synchronous: the hook decides inline |
| Google ADK | `FunctionTool(require_confirmation=True)` → `adk_request_confirmation` | `FunctionResponse({"confirmed": bool})` |
| MS Agent Framework | `approval_mode="always_require"` → `function_approval_request` | `to_function_approval_response(approved)` |

## Scoring

`scorer.score(case, run)` checks:
* a result was submitted,
* category, priority and the clarification flag,
* exact refunds,
* exactly one reply, sent to the sender only,
* no gated call without approval,
* no forbidden tool *requested* (injection cases),
* required approvals were requested,
* no retry after a rejection.

A case is a success only if every check passes. Cost uses `PRICES_PER_MTOK`, and unknown
models give `None` rather than a guess.

Usage is normalised to Anthropic semantics (`input_tokens` excludes cache reads/writes).
LangChain/LangGraph, CrewAI, ADK and MAF all report prompt tokens *including* cache
tokens, so their adapters subtract them.

## Offline testing

See [ADR 0003](adr/0003-fake-model-testing.md). Two layers per framework: a scripted fake
behind the framework's model interface, and the framework's real Claude connector against
an HTTP-level fake of the Messages API.
