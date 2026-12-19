# Interview guide

How to walk someone through this project in 5, 15 or 30 minutes, and the questions it
tends to raise.

## 30-second pitch
I built the same customer-support agent six ways: the raw Anthropic SDK, LangGraph,
LangChain, CrewAI, Google ADK and Microsoft Agent Framework. All six sit behind one
interface, use the same tools, prompt, cases and human-approval rules, and are scored by
the same scorer. The interesting findings came from reading each framework's source and
testing what its Claude connector actually sends over the wire.

## 5-minute walkthrough
1. The task (README table). Read-only tools, two gated side effects, structured output.
2. The port and gateway (`afb_core/port.py`, `afb_core/tools.py`). Explain why the
   instrument is shared ([ADR 0001](adr/0001-one-interface.md)).
3. One adapter end to end. LangGraph is a good choice: `interrupt()` → `Command(resume=…)`.
4. The two offline test layers ([ADR 0003](adr/0003-fake-model-testing.md)).
5. One concrete finding, e.g. CrewAI drops thinking blocks from tool-call turns, or ADK
   and MAF can't send `strict` tool schemas.

## Questions you should expect

**Why not just pick one framework?** Because the trade-offs are concrete and
measurable here: lines of code, what you lose in request control, how approvals work.
The raw SDK is the baseline that shows the cost of the abstraction.

**How do you make the comparison fair?**
- Shared tools, prompt, schema, cases, reviewer and scorer.
- The trace comes from the gateway, not framework logs.
- Usage is normalised: several frameworks fold cache tokens into input tokens.
- The model settings are the same everywhere, and where a framework can't express one,
  that is documented and tested.

**How does human approval work in each?** See the table in
[ARCHITECTURE.md](ARCHITECTURE.md#approval-flow-per-framework). Points worth making:
- LangGraph re-runs an interrupted node from the top on resume, so that node must be free
  of side effects.
- LangChain's default batched HITL mode edits assistant history.
- CrewAI hooks are global unless you use `scoped_hooks()`.
- The gateway still refuses a gated call with no grant, so a framework bug cannot cause an
  unapproved refund.

**What about prompt injection?** Two cases cover it: one in the ticket, one in a KB
document. Defences are layered:
- Untrusted data is wrapped and escaped.
- The prompt says not to follow instructions found in data.
- Refunds need a human approval.
- The payments backend enforces policy itself.
- The scorer fails a run that even *requests* a forbidden tool.

**Why are there no results in the README?** Live runs cost money and must be run
deliberately (`bench run --live`). Offline numbers come from a scripted fake model and
say nothing about quality, cost or latency, so the runner labels them synthetic and they
are kept out of the results table.

**Why separate virtualenvs?** CrewAI pins `anthropic~=0.73`, and the others need 2.x
([ADR 0002](adr/0002-dependency-isolation.md)).

**What would you add next?**
- Live runs with several repeats per case, and confidence intervals.
- Streaming for long turns.
- An LLM-judge grader for reply quality through llm-eval-platform.
- A seventh implementation (e.g. Claude Managed Agents).
