"""Score saved eval runs and write evals/report.md: `python -m app.evals.report RUN.json ...`.

No API calls: it reads run files written by run.py. Agent runs are listed in the order given,
so `report v2.json v3.json` shows the change from v2 to v3 with deltas. Retrieval-only runs
get their own table.
"""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.agent.schemas import AgentResult
from app.evals.cases import EvalCase, load_cases
from app.evals.checks import Score, retrieval_hit, score
from app.evals.run import default_evals_dir


@dataclass
class CaseRun:
    case: EvalCase
    repeat: int
    result: AgentResult | None  # None: the LLM call failed
    score: Score | None
    error: str | None


@dataclass
class AgentRun:
    path: Path
    meta: dict[str, Any]
    runs: list[CaseRun]
    # True when this run repeats the previous run's configuration (set with --reruns): its delta
    # column then shows noise, not an improvement or regression.
    rerun: bool = False

    @property
    def label(self) -> str:
        if self.meta.get("label"):
            return str(self.meta["label"])
        return f"prompt v{self.meta['prompt_version']} · {self.meta['retrieval_mode']}"


@dataclass
class RetrievalRun:
    path: Path
    meta: dict[str, Any]
    found: dict[str, list[tuple[str, str]]]  # case id -> (doc_id, section) top 5

    @property
    def label(self) -> str:
        base = f"{self.meta['retrieval_mode']} @ {self.meta['git_commit']}"
        return f"{self.meta['label']} ({base})" if self.meta.get("label") else base


def load_run(path: Path, cases: dict[str, EvalCase]) -> AgentRun | RetrievalRun:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta, records = data["meta"], data["records"]
    known = [r for r in records if r["case_id"] in cases]  # cases removed since are skipped
    if meta["mode"] == "retrieval":
        return RetrievalRun(
            path, meta, {r["case_id"]: [(d, s) for d, s, _ in r["found"]] for r in known}
        )
    runs = []
    for r in known:
        case = cases[r["case_id"]]
        if "result" in r:
            result = AgentResult.model_validate(r["result"])
            runs.append(CaseRun(case, r["repeat"], result, score(case, result), None))
        else:
            runs.append(CaseRun(case, r["repeat"], None, None, r.get("error", "unknown error")))
    return AgentRun(path, meta, runs)


# --- metrics -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rate:
    hits: int
    total: int

    @property
    def value(self) -> float | None:
        return self.hits / self.total if self.total else None

    def __str__(self) -> str:
        if not self.total:
            return "–"
        return f"{100 * self.hits / self.total:.1f} % ({self.hits}/{self.total})"


def rate(values: list[bool | None]) -> Rate:
    applicable = [v for v in values if v is not None]
    return Rate(sum(applicable), len(applicable))


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def _scores(run: AgentRun) -> list[Score | None]:
    return [cr.score for cr in run.runs]


def _check(run: AgentRun, name: str) -> Rate:
    # Runs whose LLM call failed have no score: they are left out here, counted as failures in
    # "All checks pass", and listed under "LLM errors".
    return rate([getattr(cr.score, name) for cr in run.runs if cr.score])


def rate_metrics(run: AgentRun) -> dict[str, Rate]:
    scores = _scores(run)
    return {
        "All checks pass (per case run)": rate([s.passed if s else False for s in scores]),
        "Retrieval hit@5, document": _check(run, "doc_hit"),
        "Retrieval hit@5, section": _check(run, "section_hit"),
        "Answer fact accuracy": _check(run, "facts_ok"),
        "Tool-call accuracy": _check(run, "tools_ok"),
        "Expected behaviour": _check(run, "behaviour_ok"),
        "Refusal accuracy (should refuse/hand off)": _check(run, "refusal_ok"),
        "False refusals (should answer)": _check(run, "false_refusal"),
        "Citation present where required": _check(run, "citation_ok"),
        "Number grounding, first draft": rate(
            [s.grounded_first_draft if s else None for s in scores]
        ),
        "Answer language matches question": _check(run, "language_ok"),
        "Formal Sie style (German answers)": _check(run, "formal_sie_ok"),
        "Says 'not covered' before handoff": _check(run, "not_covered_ok"),
        "Guardrail events as expected": _check(run, "events_ok"),
    }


# Lower is better for these (the delta column is read the other way round).
LOWER_IS_BETTER = {"False refusals (should answer)"}


def cost_latency(run: AgentRun) -> dict[str, str]:
    llm_results = [cr.result for cr in run.runs if cr.result and cr.result.usage.llm_calls > 0]
    totals = [r.latency_ms.total for r in llm_results]
    costs = [r.usage.cost_usd for r in llm_results]
    total = sum(costs, Decimal(0))
    avg = total / len(costs) if costs else Decimal(0)
    rate_chf = Decimal(run.meta.get("usd_chf_rate", "0.80"))
    p50, p95 = percentile(totals, 50), percentile(totals, 95)
    calls = [r.usage.llm_calls for r in llm_results]
    return {
        "Case runs (with an LLM call)": f"{len(run.runs)} ({len(llm_results)})",
        "LLM errors": str(sum(cr.error is not None for cr in run.runs)),
        "Latency p50 / p95 (LLM requests)": (
            f"{p50 / 1000:.1f} s / {p95 / 1000:.1f} s" if p50 and p95 else "–"
        ),
        "Avg LLM calls per request": f"{sum(calls) / len(calls):.2f}" if calls else "–",
        "Avg cost per request": f"USD {avg:.5f} (CHF {avg * rate_chf:.5f})",
        "Total cost of the run": f"USD {total:.4f} (CHF {total * rate_chf:.4f})",
    }


def citation_paths(run: AgentRun) -> Counter[str]:
    return Counter(cr.score.citation_path for cr in run.runs if cr.score and cr.score.citation_path)


def guardrail_events(run: AgentRun) -> Counter[str]:
    return Counter(e.type for cr in run.runs if cr.result for e in cr.result.guardrail_events)


# --- rendering ---------------------------------------------------------------------------------


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return out


def _delta(before: Rate, after: Rate, lower_is_better: bool, neutral: bool = False) -> str:
    """The change in percentage points. `neutral`: both runs have the same configuration, so the
    difference is run-to-run variation and gets no ✅/⚠️ verdict."""
    if before.value is None or after.value is None:
        return "–"
    points = 100 * (after.value - before.value)
    if abs(points) < 0.05:
        return "±0"
    if neutral:
        return f"{points:+.1f} pp"
    better = points < 0 if lower_is_better else points > 0
    return f"{points:+.1f} pp {'✅' if better else '⚠️'}"


def _excerpt(text: str, limit: int = 180) -> str:
    flat = " ".join(text.split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def render_runs_table(agent: list[AgentRun], retrieval: list[RetrievalRun]) -> list[str]:
    rows = []
    every: list[AgentRun | RetrievalRun] = [*agent, *retrieval]
    for run in every:
        m = run.meta
        rows.append(
            [
                run.label,
                m["mode"],
                f"`{run.path.name}`",
                f"`{m['git_commit']}`",
                ", ".join(m["models_seen"]) or "–",
                m["effort"] if m["mode"] == "agent" else "–",
                str(m["repeats"]),
                str(len(m["case_ids"])),
                f"USD {Decimal(m['total_cost_usd']):.4f}",
                m["started_at"],
            ]
        )
    header = ["Config", "Mode", "Run file", "Commit", "Model", "Effort", "Repeats", "Cases"]
    return _table([*header, "Cost", "Started (UTC)"], rows)


def render_metrics(agent: list[AgentRun]) -> list[str]:
    metrics = [rate_metrics(r) for r in agent]
    header = ["Metric", *(r.label for r in agent)]
    if len(agent) > 1:
        header += [
            f"Δ {agent[i - 1].label} → {agent[i].label}"
            + (" (same config, noise)" if agent[i].rerun else "")
            for i in range(1, len(agent))
        ]
    rows = []
    for name in metrics[0]:
        row = [name, *(str(m[name]) for m in metrics)]
        row += [
            _delta(metrics[i - 1][name], metrics[i][name], name in LOWER_IS_BETTER, agent[i].rerun)
            for i in range(1, len(agent))
        ]
        rows.append(row)
    ops = [cost_latency(r) for r in agent]
    for name in ops[0]:
        rows.append([name, *(o[name] for o in ops), *("" for _ in range(1, len(agent)))])
    return _table(header, rows)


def render_categories(agent: list[AgentRun]) -> list[str]:
    categories = sorted({cr.case.category for r in agent for cr in r.runs})
    rows = []
    for category in categories:
        row: list[str] = [category]
        for run in agent:
            in_cat = [cr for cr in run.runs if cr.case.category == category]
            row.append(str(rate([cr.score.passed if cr.score else False for cr in in_cat])))
        rows.append(row)
    return _table(["Category", *(r.label for r in agent)], rows)


def render_counters(agent: list[AgentRun], title: str, counts: list[Counter[str]]) -> list[str]:
    keys = sorted(set().union(*counts))
    rows = [[k, *(str(c.get(k, 0)) for c in counts)] for k in keys]
    return _table([title, *(r.label for r in agent)], rows)


def render_per_case(agent: list[AgentRun], cases: list[EvalCase]) -> list[str]:
    rows = []
    for case in cases:
        row = [f"`{case.id}`", case.category, case.language]
        for run in agent:
            mine = [cr for cr in run.runs if cr.case.id == case.id]
            passed = sum(1 for cr in mine if cr.score and cr.score.passed)
            behaviours = Counter(cr.score.behaviour if cr.score else "error" for cr in mine)
            seen = ", ".join(f"{b}×{n}" if n > 1 else b for b, n in behaviours.items())
            row.append(f"{passed}/{len(mine)} ({seen})" if mine else "–")
        rows.append(row)
    return _table(["Case", "Category", "Lang", *(r.label for r in agent)], rows)


def render_failures(run: AgentRun) -> list[str]:
    rows = []
    for cr in run.runs:
        if cr.score and cr.score.passed:
            continue
        problems = "; ".join(cr.score.problems) if cr.score else f"LLM error: {cr.error}"
        answer = _excerpt(cr.result.answer) if cr.result else ""
        rows.append([f"`{cr.case.id}`", str(cr.repeat), _excerpt(problems, 200), answer])
    if not rows:
        return ["No failures."]
    return _table(["Case", "Run", "Failed checks", "Answer (excerpt)"], rows)


def render_retrieval(runs: list[RetrievalRun], cases: list[EvalCase]) -> list[str]:
    with_docs = [c for c in cases if c.expect.docs]
    rows = []
    for run in runs:
        hits = [retrieval_hit(c, run.found.get(c.id, [])) for c in with_docs if c.id in run.found]
        rows.append(
            [
                run.label,
                str(rate([d for d, _ in hits])),
                str(rate([s for _, s in hits])),
            ]
        )
    lines = _table(["Retrieval", "hit@5 document", "hit@5 section"], rows)
    for run in runs:
        misses = [
            c
            for c in with_docs
            if c.id in run.found and retrieval_hit(c, run.found[c.id])[1] is False
        ]
        if misses:
            lines += ["", f"Section misses, {run.label}:", ""]
            for c in misses:
                got = ", ".join(f"{d} § {s}" for d, s in run.found[c.id])
                lines.append(f"- `{c.id}`: expected {' / '.join(c.expect.docs)}; got {got}")
    return lines


def render(
    agent: list[AgentRun], retrieval: list[RetrievalRun], cases: list[EvalCase], notes: str
) -> str:
    lines = [
        "# LeaseMate eval report",
        "",
        "Generated by `make eval-report` from the run files in `evals/runs/` (no API calls). "
        "Cases: `evals/cases.jsonl`. Every number below is recomputed from the saved agent "
        "results with the rule-based checks in `backend/app/evals/checks.py`.",
        "",
    ]
    if notes.strip():
        lines += [notes.strip(), ""]
    lines += ["## Runs", "", *render_runs_table(agent, retrieval), ""]
    if agent:
        lines += [
            "## Metrics" + (" (before → after)" if len(agent) > 1 else ""),
            "",
            "Rates are over all case runs the check applies to (cases × repeats). Latency and "
            "cost are over requests that called the LLM (guardrail blocks cost nothing).",
            "",
            *render_metrics(agent),
            "",
            "## Pass rate by category",
            "",
            *render_categories(agent),
            "",
            "## Citation paths (answers written by the model)",
            "",
            *render_counters(agent, "Path", [citation_paths(r) for r in agent]),
            "",
            "## Guardrail events",
            "",
            *render_counters(agent, "Event", [guardrail_events(r) for r in agent]),
            "",
            "## Per case (passed runs / runs, observed behaviour)",
            "",
            *render_per_case(agent, cases),
            "",
        ]
    if retrieval:
        lines += [
            "## Retrieval only (question as query, top 5, no LLM)",
            "",
            *render_retrieval(retrieval, cases),
            "",
        ]
    for run in agent:
        lines += [f"## Failures: {run.label} (`{run.path.name}`)", "", *render_failures(run), ""]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run files, oldest config first")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--notes", type=Path, help="Markdown inserted under the title")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--labels", help="comma-separated config names for the agent runs, in order (overrides)"
    )
    parser.add_argument(
        "--reruns",
        default="",
        help="comma-separated 1-based positions of agent runs that repeat the previous run's "
        "configuration; their deltas are shown without a better/worse verdict",
    )
    args = parser.parse_args()

    evals_dir = default_evals_dir()
    cases = load_cases(args.cases or evals_dir / "cases.jsonl")
    by_id = {c.id: c for c in cases}
    loaded = [load_run(p, by_id) for p in args.runs]
    agent = [r for r in loaded if isinstance(r, AgentRun)]
    retrieval = [r for r in loaded if isinstance(r, RetrievalRun)]
    if args.labels:
        names = args.labels.split(",")
        if len(names) != len(agent):
            parser.error(f"--labels has {len(names)} names for {len(agent)} agent runs")
        for run, name in zip(agent, names, strict=True):
            run.meta["label"] = name.strip()
    for position in filter(None, (p.strip() for p in args.reruns.split(","))):
        index = int(position) - 1
        if not 1 <= index < len(agent):
            parser.error(f"--reruns {position}: needs a previous agent run to compare with")
        agent[index].rerun = True
    notes = args.notes.read_text(encoding="utf-8") if args.notes else ""
    out = args.out or evals_dir / "report.md"
    out.write_text(render(agent, retrieval, cases, notes), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
