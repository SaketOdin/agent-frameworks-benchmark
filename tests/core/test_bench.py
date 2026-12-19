"""The runner, the HTTP API and the line counter, driven by the framework-free replay agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import afb_impls
from afb_bench import cli
from afb_bench.loc import FILES, count_all, count_source


@pytest.fixture
def replay_impl(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setitem(afb_impls.IMPLS, "replay", "tests.core.replay")
    monkeypatch.setattr(cli, "IMPLS", afb_impls.IMPLS)
    return "replay"


def test_loc_ignores_docstrings_comments_and_the_fake() -> None:
    src = '''"""Module doc."""
import os  # a comment

# a full-line comment
def f(x):
    """Doc
    string."""
    return (x +
            1)


def build_scripted(script):
    return script
# --------------------------------------------------------------- offline fake
class Fake:
    pass
'''
    assert count_source(src) == 4  # import, def, return (2 physical lines)


def test_loc_counts_every_impl() -> None:
    counts = count_all()
    assert set(counts) == set(FILES) == set(afb_impls.IMPLS)
    assert all(n > 20 for n in counts.values())


def test_offline_run_writes_json_and_markdown(replay_impl: str, tmp_path: Path) -> None:
    code = cli.main(["run", "--impl", "all", "--out", str(tmp_path)])
    files = sorted(tmp_path.iterdir())
    data = json.loads(next(f for f in files if f.suffix == ".json").read_text(encoding="utf-8"))
    assert data["mode"] == "offline"
    replay = next(s for s in data["summary"] if s["impl"] == "replay")
    assert replay["successes"] == replay["cases"] == 9
    md = next(f for f in files if f.suffix == ".md").read_text(encoding="utf-8")
    assert "| replay | 9/9 |" in md and "synthetic" in md
    # frameworks not installed in this env are skipped, never faked
    assert code == 0 and set(data["skipped"]) == {n for n, e in afb_impls.available().items() if e}


def test_report_refuses_to_mix_live_and_offline(tmp_path: Path) -> None:
    for mode in ("live", "offline"):
        (tmp_path / f"{mode}.json").write_text(json.dumps({"mode": mode, "cases": []}), encoding="utf-8")
    assert cli.main(["report", str(tmp_path / "live.json"), str(tmp_path / "offline.json")]) == 2


def test_api_scripted_mode(replay_impl: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from afb_bench.api import app

    monkeypatch.delenv("AFB_API_MODE", raising=False)
    client = TestClient(app)
    r = client.post("/v1/triage/replay", json={"case_id": "c02-refund-in-policy"})
    assert r.status_code == 200
    body: dict[str, Any] = r.json()
    assert body["text"].startswith("category=refund ") and "refunds=[ORD-1002:49.00]" in body["text"]
    rejected = client.post("/v1/triage/replay", json={"case_id": "c04-refund-rejected"}).json()
    assert "refunds=[]" in rejected["text"]
    assert client.post("/v1/triage/nope", json={}).status_code == 404
    assert client.post("/v1/triage/replay", json={}).status_code == 422
