"""HTTP API: ``POST /v1/triage/{impl}`` (the llm-eval-platform HTTP target calls this).

Modes, chosen by ``AFB_API_MODE``:

* ``scripted`` (default): the request must name a ``case_id``; the case's golden
  script drives the framework's fake model. No API calls. For wiring demos only.
* ``live``: the implementation calls Claude for real (billed, needs credentials).

The reviewer is always the scripted one: ``approvals`` maps tool -> approve|reject.

    uvicorn afb_bench.api:app --port 8100
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from afb_core.approval import ScriptedApprover, Verdict
from afb_core.cases import CASES_BY_ID
from afb_core.schema import AgentRun, Ticket
from afb_impls import IMPLS, load

app = FastAPI(title="agent-frameworks-benchmark", version="0.1.0")


class TriageRequest(BaseModel):
    ticket: Ticket | None = None
    case_id: str | None = None
    approvals: dict[str, Verdict] = Field(default_factory=dict)


class TriageResponse(BaseModel):
    impl: str
    mode: str
    text: str  # one-line digest for text graders (contains / regex)
    run: AgentRun


def digest(run: AgentRun) -> str:
    if run.result is None:
        return f"error={run.error}"
    r = run.result
    refunds = ",".join(f"{a.order_id}:{a.amount:.2f}" for a in r.actions_taken if a.kind == "refund_issued")
    replies = sum(a.kind == "reply_sent" for a in r.actions_taken)
    return (f"category={r.category.value} priority={r.priority.value} "
            f"needs_clarification={str(r.needs_clarification).lower()} refunds=[{refunds}] replies={replies}")


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"status": "ok", "mode": os.environ.get("AFB_API_MODE", "scripted")}


@app.post("/v1/triage/{impl}", response_model=TriageResponse)
def triage(impl: str, req: TriageRequest) -> TriageResponse:
    if impl not in IMPLS:
        raise HTTPException(404, f"unknown implementation {impl!r}")
    try:
        module = load(impl)
    except ImportError as exc:
        raise HTTPException(501, f"{impl} is not installed in this environment: {exc}") from exc
    mode = os.environ.get("AFB_API_MODE", "scripted")
    case = CASES_BY_ID.get(req.case_id or "")
    ticket = req.ticket or (case.ticket if case else None)
    if ticket is None:
        raise HTTPException(422, "send a ticket or a known case_id")
    approvals = req.approvals or (dict(case.approvals) if case else {})
    if mode == "live":
        agent = module.build()
    elif case is not None:
        agent = module.build_scripted(case.script)
    else:
        raise HTTPException(422, "scripted mode replays a case: send a known case_id (or set AFB_API_MODE=live)")
    run = agent.run(ticket, ScriptedApprover(approvals))
    return TriageResponse(impl=impl, mode=mode, text=digest(run), run=run)
