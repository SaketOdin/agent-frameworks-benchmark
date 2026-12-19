"""The six implementations. Each lives in one module exposing:

* ``build(config) -> TriageAgent``           real Claude (needs credentials)
* ``build_scripted(script) -> TriageAgent``  scripted fake model (offline tests)

Modules are imported lazily: each one needs its own framework installed, and the
frameworks are deliberately not installed together (see docs/adr/0002).
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

IMPLS: dict[str, str] = {
    "raw": "afb_impls.raw_sdk",
    "langgraph": "afb_impls.langgraph_impl",
    "langchain": "afb_impls.langchain_impl",
    "crewai": "afb_impls.crewai_impl",
    "google_adk": "afb_impls.google_adk_impl",
    "ms_agent_framework": "afb_impls.ms_agent_framework_impl",
}


# Top-level packages each implementation needs at run time. Checked explicitly because some
# modules import their SDK lazily (raw_sdk imports ``anthropic`` inside functions), so a
# successful module import alone does not prove the implementation can run here.
REQUIRES: dict[str, tuple[str, ...]] = {
    "raw": ("anthropic",),
    "langgraph": ("langgraph", "langchain_anthropic"),
    "langchain": ("langchain", "langchain_anthropic"),
    "crewai": ("crewai",),
    "google_adk": ("google.adk",),
    "ms_agent_framework": ("agent_framework",),
}


def _missing(packages: tuple[str, ...]) -> str | None:
    for pkg in packages:
        try:
            if importlib.util.find_spec(pkg) is None:
                return f"No module named {pkg!r}"
        except ModuleNotFoundError:  # parent package of a dotted name is absent
            return f"No module named {pkg!r}"
    return None


def load(name: str) -> ModuleType:
    if name not in IMPLS:
        raise KeyError(f"unknown implementation {name!r}; choose from {sorted(IMPLS)}")
    return importlib.import_module(IMPLS[name])


def available() -> dict[str, str | None]:
    """impl -> None if importable here, else the import error."""
    out: dict[str, str | None] = {}
    for name in IMPLS:
        missing = _missing(REQUIRES.get(name, ()))
        if missing:
            out[name] = missing
            continue
        try:
            load(name)
            out[name] = None
        except ImportError as exc:
            out[name] = str(exc)
    return out
