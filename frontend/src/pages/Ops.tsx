import { useCallback, useEffect, useState } from "react";
import { fetchOps, type OpsSummary } from "../api";
import { chf, duration, time } from "../format";
import type { Strings } from "../i18n";

// Kept for this browser tab only (sessionStorage), never in the URL.
const TOKEN_KEY = "leasemate.opsToken";

type State =
  | { status: "idle" | "loading" }
  | { status: "ok"; summary: OpsSummary; loadedAt: Date }
  | { status: "error"; kind: "unauthorized" | "disabled" | "unavailable" };

export default function Ops({ s }: { s: Strings }) {
  const [token, setToken] = useState(() => sessionStorage.getItem(TOKEN_KEY) ?? "");
  const [input, setInput] = useState("");
  const [state, setState] = useState<State>({ status: "idle" });
  const o = s.ops;

  const load = useCallback(async (t: string) => {
    setState({ status: "loading" });
    const r = await fetchOps(t);
    if (r.ok) {
      setState({ status: "ok", summary: r.summary, loadedAt: new Date() });
    } else {
      if (r.kind === "unauthorized") {
        sessionStorage.removeItem(TOKEN_KEY);
        setToken("");
      }
      setState({ status: "error", kind: r.kind });
    }
  }, []);

  useEffect(() => {
    if (token) void load(token);
  }, [token, load]);

  const error = state.status === "error" ? <div className="notice" role="alert">{o[state.kind]}</div> : null;

  if (!token) {
    return (
      <div className="page ops">
        <h2>{o.title}</h2>
        <p className="muted">{o.internal}</p>
        <form
          className="token-form"
          onSubmit={(e) => {
            e.preventDefault();
            const t = input.trim();
            if (!t) return;
            sessionStorage.setItem(TOKEN_KEY, t);
            setInput("");
            setToken(t);
          }}
        >
          <label htmlFor="ops-token">{o.tokenLabel}</label>
          <input id="ops-token" type="password" value={input} onChange={(e) => setInput(e.target.value)} autoComplete="off" />
          <button type="submit" className="primary">
            {o.open}
          </button>
        </form>
        {error}
        <figure className="preview">
          <figcaption>{o.previewCaption}</figcaption>
          <div className="preview-frame">
            <span className="preview-badge" aria-hidden="true">
              {o.previewBadge}
            </span>
            <a href="/ops-preview.png" target="_blank" rel="noreferrer">
              <img src="/ops-preview.png" alt={o.previewAlt} width={1112} height={962} loading="lazy" />
            </a>
          </div>
        </figure>
      </div>
    );
  }

  return (
    <div className="page ops">
      <div className="page-head">
        <div>
          <h2>{o.title}</h2>
          <p className="muted">{o.intro}</p>
        </div>
        <div className="actions">
          <button type="button" onClick={() => void load(token)} disabled={state.status === "loading"}>
            {o.refresh}
          </button>
          <button
            type="button"
            className="ghost"
            onClick={() => {
              sessionStorage.removeItem(TOKEN_KEY);
              setToken("");
              setState({ status: "idle" });
            }}
          >
            {o.forget}
          </button>
        </div>
      </div>
      {error}
      {state.status === "ok" && <Dashboard summary={state.summary} s={s} />}
    </div>
  );
}

function Dashboard({ summary, s }: { summary: OpsSummary; s: Strings }) {
  const o = s.ops;
  const t = summary.today;
  const spent = Number(t.spent_chf);
  const budget = Number(t.budget_chf);
  // A budget of 0 means "no paid calls at all": that is fully used, not 0 % used.
  const used = budget > 0 ? Math.min(100, (spent / budget) * 100) : 100;
  const level = used >= 90 ? "critical" : used >= 70 ? "warning" : "ok";
  const maxEvents = Math.max(1, ...summary.guardrail_events.map((e) => e.count));

  return (
    <div className="dashboard">
      <h3 className="section-title">{o.today(t.timezone)}</h3>
      <div className="tiles">
        <div className="tile">
          <div className="tile-label">{o.requests}</div>
          <div className="tile-value">{t.requests}</div>
          <div className="tile-note">{o.breakdown(t.cache_hits, t.blocked, t.llm_errors)}</div>
        </div>
        <div className="tile">
          <div className="tile-label">{o.latency}</div>
          <div className="tile-value">
            {duration(t.latency_p50_ms)} <span className="tile-sep">/</span> {duration(t.latency_p95_ms)}
          </div>
          <div className="tile-note">{o.latencyNote(t.llm_requests)}</div>
        </div>
        <div className="tile">
          <div className="tile-label">{o.avgCost}</div>
          <div className="tile-value">{chf(t.avg_cost_chf)}</div>
          <div className="tile-note">{o.latencyNote(t.llm_requests)}</div>
        </div>
        <div className="tile">
          <div className="tile-label">{o.spend}</div>
          <div className="tile-value">
            {chf(t.spent_chf)} <span className="tile-of">/ {chf(t.budget_chf)}</span>
          </div>
          <div
            className={`meter meter-${level}`}
            role="meter"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(used)}
            aria-label={o.spend}
          >
            <div className="meter-fill" style={{ width: `${used}%` }} />
          </div>
          <div className="tile-note">
            {level !== "ok" && <span aria-hidden="true">⚠ </span>}
            {o.budgetLeft(Math.round(used))}
          </div>
        </div>
      </div>

      <h3 className="section-title">{o.events}</h3>
      {summary.guardrail_events.length === 0 ? (
        <p className="muted">{o.noEvents}</p>
      ) : (
        <ul className="bars">
          {summary.guardrail_events.map((e) => (
            <li key={e.type} title={`${e.type}: ${e.count}`}>
              <code className="bar-label">{e.type}</code>
              <span className="bar-track">
                <span className="bar-fill" style={{ width: `${(e.count / maxEvents) * 100}%` }} />
              </span>
              <span className="bar-value">{e.count}</span>
            </li>
          ))}
        </ul>
      )}

      <h3 className="section-title">{o.recent}</h3>
      {summary.recent.length === 0 ? (
        <p className="muted">{o.noRequests}</p>
      ) : (
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>{o.cols.time}</th>
                <th>{o.cols.question}</th>
                <th>{o.cols.lang}</th>
                <th>{o.cols.outcome}</th>
                <th className="num">{o.cols.latency}</th>
                <th className="num">{o.cols.cost}</th>
                <th>{o.cols.events}</th>
              </tr>
            </thead>
            <tbody>
              {summary.recent.map((r, i) => (
                <tr key={i}>
                  <td className="nowrap muted">{time(r.created_at, t.timezone)}</td>
                  <td className="question" title={r.question_redacted}>
                    {r.question_redacted}
                  </td>
                  <td>{r.language?.toUpperCase() ?? o.noData}</td>
                  <td className="nowrap">
                    {r.cache_hit ? <span className="badge badge-cached">{o.cacheHit}</span> : <code>{r.stop_reason}</code>}
                    {r.tools.length > 0 && <div className="muted small">{r.tools.join(", ")}</div>}
                  </td>
                  <td className="num nowrap">{duration(r.latency_total_ms)}</td>
                  <td className="num nowrap">{chf(r.cost_chf)}</td>
                  <td>
                    {r.guardrail_events.map((e, j) => (
                      <span key={j} className="badge badge-event">
                        {e}
                      </span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
