import { useId } from "react";
import type { AgentResult, Citation, SearchDocument, ToolCall } from "../api";
import { Answer, chf, citedSources, duration, money, type CiteRenderer } from "../format";
import type { Strings } from "../i18n";

type Props = { result: AgentResult; s: Strings };

export default function AnswerCard({ result, s }: Props) {
  const documents = searchDocuments(result.tool_calls);
  const baseId = useId();
  const { ordered, numberOf } = numberCitations(result.answer, result.citations);
  const anchor = (n: number) => `${baseId}-src-${n}`;

  // Inline markers become [n] links to the matching entry in the sources list (same source,
  // same number). A marker that matches no citation keeps its text.
  const cite: CiteRenderer = (source, key) => {
    const n = numberOf(source);
    if (n === undefined) {
      return (
        <span key={key} className="cite-mark">
          {source}
        </span>
      );
    }
    return (
      <a
        key={key}
        href={`#${anchor(n)}`}
        className="cite-ref"
        title={source}
        aria-label={`${s.sources} ${n}: ${source}`}
        onClick={(e) => {
          // Not a hash navigation: the hash is the page router's. Open and show the entry.
          e.preventDefault();
          const entry = document.getElementById(anchor(n));
          if (entry instanceof HTMLDetailsElement) {
            entry.open = true;
            entry.scrollIntoView({ behavior: "smooth", block: "nearest" });
            entry.classList.remove("flash");
            void entry.offsetWidth; // restart the highlight animation
            entry.classList.add("flash");
          }
        }}
      >
        [{n}]
      </a>
    );
  };

  return (
    <div className="answer-card">
      <Answer text={result.answer} cite={cite} />

      {ordered.length > 0 && (
        <section className="citations">
          <h4>{s.sources}</h4>
          {ordered.map((c, i) => (
            <CitationItem
              key={`${c.doc_id}|${c.section}`}
              id={anchor(i + 1)}
              n={i + 1}
              citation={c}
              doc={findDoc(documents, c)}
              s={s}
            />
          ))}
        </section>
      )}

      <details className="how">
        <summary>{s.howIGotThis}</summary>
        <div className="how-body">
          <h5>{s.toolCalls}</h5>
          {result.tool_calls.length === 0 ? (
            <p className="muted">{s.noToolCalls}</p>
          ) : (
            <ol className="tool-list">
              {result.tool_calls.map((call, i) => (
                <ToolCallItem key={i} call={call} s={s} />
              ))}
            </ol>
          )}
          <h5>{s.guardrailEvents}</h5>
          {result.guardrail_events.length === 0 ? (
            <p className="muted">{s.noGuardrailEvents}</p>
          ) : (
            <ul className="event-list">
              {result.guardrail_events.map((e, i) => (
                <li key={i}>
                  <span className="badge badge-event">{e.type}</span> <span className="muted">{e.detail}</span>
                </li>
              ))}
            </ul>
          )}
          <p className="muted small">
            {s.stopReason}: <code>{result.stop_reason}</code> · {result.model} · prompt v{result.prompt_version}
          </p>
        </div>
      </details>

      <Meta result={result} s={s} />
    </div>
  );
}

function Meta({ result, s }: Props) {
  const { usage, latency_ms: lat } = result;
  return (
    <div className="meta">
      {result.cached && <span className="badge badge-cached">{s.cached}</span>}
      <span title={`LLM ${duration(lat.llm)} · retrieval ${duration(lat.retrieval)} · tools ${duration(lat.tools)}`}>
        {s.latency} <strong>{duration(lat.total)}</strong>
        {!result.cached && (
          <span className="muted">
            {" "}
            (LLM {duration(lat.llm)} · search {duration(lat.retrieval)})
          </span>
        )}
      </span>
      <span>
        {s.cost} <strong>{chf(usage.cost_chf)}</strong>
      </span>
      <span>
        {s.tokens} {usage.input_tokens.toLocaleString("de-CH")} → {usage.output_tokens.toLocaleString("de-CH")}
      </span>
      <span>
        {s.llmCalls} {usage.llm_calls}
      </span>
    </div>
  );
}

type CitationItemProps = { id: string; n: number; citation: Citation; doc?: SearchDocument; s: Strings };

function CitationItem({ id, n, citation, doc, s }: CitationItemProps) {
  return (
    <details className="citation" id={id}>
      <summary>
        <span className="cite-num">[{n}]</span> <span className="cite-title">{citation.title}</span> <span className="muted">§ {citation.section}</span>{" "}
        <span className="badge">{citation.language.toUpperCase()}</span>
      </summary>
      {doc ? (
        <div className="cite-body">
          <p className="muted small">
            {s.relevance} {doc.score.toFixed(3)} · <code>{doc.doc_id}</code>
          </p>
          <blockquote>{doc.text}</blockquote>
        </div>
      ) : (
        <p className="muted small cite-body">{s.noSourceText}</p>
      )}
    </details>
  );
}

function ToolCallItem({ call, s }: { call: ToolCall; s: Strings }) {
  return (
    <li className={call.is_error ? "tool tool-error" : "tool"}>
      <div className="tool-head">
        <code>{call.name}</code>
        <span className="muted small">{duration(call.duration_ms)}</span>
      </div>
      <dl className="kv">
        {Object.entries(call.args).map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{typeof v === "string" ? v : JSON.stringify(v)}</dd>
          </div>
        ))}
      </dl>
      <ToolResult call={call} s={s} />
    </li>
  );
}

function ToolResult({ call, s }: { call: ToolCall; s: Strings }) {
  const r = call.result;
  if (r.ok === false && Array.isArray(r.errors)) {
    return (
      <ul className="tool-result error-text">
        {(r.errors as { field: string; message: string }[]).map((e, i) => (
          <li key={i}>
            <code>{e.field}</code>: {e.message}
          </li>
        ))}
      </ul>
    );
  }
  if (call.name === "search_documents") {
    const docs = (r.documents as SearchDocument[] | undefined) ?? [];
    if (docs.length === 0) return <p className="tool-result muted">{String(r.note ?? "0 " + s.hits)}</p>;
    return (
      <ul className="tool-result hits">
        {docs.map((d, i) => (
          <li key={i}>
            <span className="score">{d.score.toFixed(3)}</span> {d.title} <span className="muted">§ {d.section}</span>
          </li>
        ))}
      </ul>
    );
  }
  if (call.name === "calculate_leasing_rate") {
    return (
      <dl className="kv tool-result">
        <div>
          <dt>{s.netRate}</dt>
          <dd>{money(r.monthly_rate_net_chf)}</dd>
        </div>
        <div>
          <dt>{s.grossRate}</dt>
          <dd>
            <strong>{money(r.monthly_rate_gross_chf)}</strong> <span className="muted">(VAT {String(r.vat_pct)} %)</span>
          </dd>
        </div>
        <div>
          <dt>{s.totalCost}</dt>
          <dd>{money(r.total_cost_chf)}</dd>
        </div>
        <div>
          <dt>{s.totalInterest}</dt>
          <dd>{money(r.total_interest_chf)}</dd>
        </div>
      </dl>
    );
  }
  if (call.name === "handoff_to_advisor" && r.contact && typeof r.contact === "object") {
    // The fixed (fictional) contact details the tool returns (backend/app/agent/tools.py).
    return <p className="tool-result muted small">{Object.values(r.contact as Record<string, string>).join(" · ")}</p>;
  }
  return <p className="tool-result muted small">{JSON.stringify(r)}</p>;
}

function searchDocuments(calls: ToolCall[]): SearchDocument[] {
  return calls
    .filter((c) => c.name === "search_documents")
    .flatMap((c) => (c.result.documents as SearchDocument[] | undefined) ?? []);
}

/** Which citation an inline "Title § Section" refers to. The title may be the other language
 * version's (the backend matches citations by doc id), so the section alone is the fallback. */
function matchCitation(source: string, citations: Citation[]): number {
  const [title, ...rest] = source.split(" § ");
  const section = rest.join(" § ").trim();
  const exact = citations.findIndex((c) => c.title === title.trim() && c.section === section);
  return exact >= 0 ? exact : citations.findIndex((c) => c.section === section);
}

/** Number the citations in the order they first appear in the answer; citations the text never
 * marks inline come last. Same source, same number. */
function numberCitations(answer: string, citations: Citation[]) {
  const order: number[] = [];
  for (const source of citedSources(answer)) {
    const i = matchCitation(source, citations);
    if (i >= 0 && !order.includes(i)) order.push(i);
  }
  citations.forEach((_, i) => {
    if (!order.includes(i)) order.push(i);
  });
  return {
    ordered: order.map((i) => citations[i]),
    numberOf: (source: string): number | undefined => {
      const i = matchCitation(source, citations);
      return i >= 0 ? order.indexOf(i) + 1 : undefined;
    },
  };
}

function findDoc(docs: SearchDocument[], c: Citation): SearchDocument | undefined {
  return docs.find((d) => d.doc_id === c.doc_id && d.section === c.section);
}
