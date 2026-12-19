"""``bench`` command line.

    bench envs                                  which implementations import in this environment
    bench loc                                   lines of code per implementation
    bench run --impl all                        offline: scripted fake model (plumbing check, no API calls)
    bench run --impl all --live                 real Claude calls (costs money; needs credentials)

Each framework lives in its own environment, so ``--impl all`` runs the
implementations importable here and lists the rest as skipped. Merge per-env
result files with ``bench report results/*.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from afb_bench.loc import count_all
from afb_core.approval import ScriptedApprover
from afb_core.cases import CASES, CASES_BY_ID, Case
from afb_core.scorer import CaseScore, ImplSummary, score, summarise
from afb_impls import IMPLS, available, load

LIVE_WARNING = "LIVE mode: every case makes real, billed Claude API calls."


def run_impl(impl: str, cases: Sequence[Case], *, live: bool) -> list[CaseScore]:
    module = load(impl)
    scores = []
    for case in cases:
        agent = module.build() if live else module.build_scripted(case.script)
        run = agent.run(case.ticket, ScriptedApprover(case.approvals))
        s = score(case, run)
        scores.append(s)
        mark = "ok  " if s.success else "FAIL"
        print(f"  {mark} {impl:<20} {case.id:<26} {', '.join(s.failures)[:100]}", flush=True)
    return scores


def markdown(summaries: Sequence[ImplSummary], loc: dict[str, int], *, mode: str) -> str:
    head = ("| implementation | success | mean tool calls | input tok | output tok | cache-read tok "
            "| cost (USD) | median latency (s) | errors | LOC |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    rows = "".join(
        f"| {s.impl} | {s.successes}/{s.cases} | {s.mean_tool_calls} | {s.total_input_tokens} | "
        f"{s.total_output_tokens} | {s.total_cache_read_tokens} | "
        f"{'n/a' if s.total_cost_usd is None else f'{s.total_cost_usd:.4f}'} | {s.median_latency_s} | "
        f"{s.errors} | {loc.get(s.impl, '')} |\n"
        for s in summaries
    )
    note = "" if mode == "live" else (
        "\n_Offline mode: a scripted fake model replays golden tool calls. Tokens, cost and latency here are "
        "synthetic and say nothing about the frameworks; only `--live` numbers belong in the README._\n")
    return head + rows + note


def write_results(out_dir: Path, mode: str, scores: list[CaseScore], skipped: dict[str, str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    impls = sorted({s.impl for s in scores})
    base = out_dir / f"{stamp}-{mode}-{'+'.join(impls) or 'none'}"
    summaries = summarise(scores)
    loc = count_all()
    payload: dict[str, Any] = {
        "mode": mode, "created_at": stamp, "skipped": skipped, "loc": loc,
        "summary": [s.model_dump() for s in summaries], "cases": [s.model_dump() for s in scores],
    }
    base.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    base.with_suffix(".md").write_text(markdown(summaries, loc, mode=mode), encoding="utf-8")
    return base


def cmd_run(args: argparse.Namespace) -> int:
    names = list(IMPLS) if args.impl == "all" else [args.impl]
    cases = [CASES_BY_ID[c] for c in args.case] if args.case else list(CASES)
    mode = "live" if args.live else "offline"
    if args.live:
        print(LIVE_WARNING, file=sys.stderr)
    status = available()
    skipped = {n: f"not importable in this environment: {status[n]}" for n in names if status[n] is not None}
    if args.impl != "all" and skipped:
        print(skipped[args.impl], file=sys.stderr)
        return 2
    scores: list[CaseScore] = []
    for name in names:
        if name not in skipped:
            scores += run_impl(name, cases, live=args.live)
    for name, why in skipped.items():
        print(f"  skip {name:<20} {why[:90]}")
    base = write_results(Path(args.out), mode, scores, skipped)
    print(f"\nwrote {base}.json and {base}.md")
    print(markdown(summarise(scores), count_all(), mode=mode))
    return 0 if all(s.success for s in scores) else 1


def cmd_report(args: argparse.Namespace) -> int:
    """Merge result JSON files from several environments into one table."""
    scores: list[CaseScore] = []
    modes = set()
    for path in args.files:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        modes.add(data["mode"])
        scores += [CaseScore.model_validate(c) for c in data["cases"]]
    if len(modes) > 1:
        print("refusing to merge live and offline results", file=sys.stderr)
        return 2
    print(markdown(summarise(scores), count_all(), mode=modes.pop() if modes else "offline"))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run cases through one or all implementations")
    run.add_argument("--impl", default="all", choices=["all", *IMPLS])
    run.add_argument("--case", action="append", choices=sorted(CASES_BY_ID), help="repeatable; default all")
    run.add_argument("--live", action="store_true", help="call the real Claude API (billed)")
    run.add_argument("--out", default="results")
    report = sub.add_parser("report", help="merge result JSON files into one markdown table")
    report.add_argument("files", nargs="+")
    sub.add_parser("envs", help="which implementations import here")
    sub.add_parser("loc", help="lines of code per implementation")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "report":
        return cmd_report(args)
    if args.cmd == "envs":
        for name, err in available().items():
            print(f"{name:<20} {'ok' if err is None else 'missing: ' + err[:80]}")
        return 0
    for name, n in count_all().items():
        print(f"{name:<20} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
