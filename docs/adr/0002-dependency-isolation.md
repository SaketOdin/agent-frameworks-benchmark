# ADR 0002: One environment per framework

**Status:** Accepted

## Context
The six stacks have incompatible dependency trees. Concretely, `crewai[anthropic]` 1.15.54
pins `anthropic~=0.73.0`, while langchain-anthropic, google-adk's Anthropic connector,
agent-framework-anthropic and the raw implementation need `anthropic` 2.x. Installing all
of them together would either fail or silently test one framework against an SDK it was
never released with.

## Decision
* `afb_core` depends on pydantic only. Each framework is an optional extra
  (`.[raw]`, `.[langgraph]`, `.[langchain]`, `.[crewai]`, `.[google_adk]`, `.[ms_agent_framework]`).
* Each extra is installed into its own virtualenv, locally and in CI (a matrix with one job
  per framework, plus a core job). Implementations are imported lazily (`afb_impls.load`),
  and `bench run --impl all` runs whatever is importable and reports the rest as skipped.
* Result files from each environment are merged with `bench report`, which refuses to mix
  live and offline results.

## Consequences
* (+) Each framework runs with the dependency versions it was released for.
* (+) A broken framework release fails its own CI job only (`fail-fast: false`).
* (−) A full benchmark is six runs, not one. The Makefile and CI matrix hide most of that.
* (−) The Docker image carries one framework at a time (`--build-arg EXTRA=...`).
