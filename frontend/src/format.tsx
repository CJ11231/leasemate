import type { ReactNode } from "react";

// A tiny renderer for the model's answers: paragraphs, "- " / "1. " lists, **bold** and
// [Title § Section] citation markers. It builds React elements (no innerHTML), so model output
// can never inject markup.

const INLINE = /(\*\*[^*]+\*\*|\[[^\]]+ § [^\]]+\])/g;
const MARKER = /\[([^\]]+ § [^\]]+)\]/g;

/** Renders one "Title § Section" source; the caller decides how (e.g. a numbered link). */
export type CiteRenderer = (source: string, key: string) => ReactNode;

/** The sources inside one marker: "[A § x; B § y]" holds two. */
function splitMarker(content: string): string[] {
  const parts = content.split(/\s*;\s*/).filter((p) => p.includes(" § "));
  return parts.length ? parts : [content];
}

/** Every cited source in the order it first appears in the text (duplicates included). */
export function citedSources(text: string): string[] {
  return [...text.matchAll(MARKER)].flatMap((m) => splitMarker(m[1]));
}

function inline(text: string, cite: CiteRenderer): ReactNode[] {
  return text.split(INLINE).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("[") && part.includes(" § ")) {
      return <span key={i}>{splitMarker(part.slice(1, -1)).map((src, j) => cite(src, `${i}-${j}`))}</span>;
    }
    return part;
  });
}

const plainCite: CiteRenderer = (source, key) => (
  <span key={key} className="cite-mark">
    {source}
  </span>
);

const BULLET = /^\s*(?:[-*•]|\d+[.)])\s+/;

export function Answer({ text, cite = plainCite }: { text: string; cite?: CiteRenderer }) {
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  let para: string[] = [];

  const flushPara = () => {
    if (para.length) {
      blocks.push(
        <p key={blocks.length}>
          {para.map((line, i) => (
            <span key={i}>
              {i > 0 && <br />}
              {inline(line, cite)}
            </span>
          ))}
        </p>,
      );
      para = [];
    }
  };
  const flushList = () => {
    if (list) {
      const items = list.items.map((item, i) => <li key={i}>{inline(item, cite)}</li>);
      blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
      list = null;
    }
  };

  for (const line of text.split("\n")) {
    if (!line.trim()) {
      flushPara();
      flushList();
    } else if (BULLET.test(line)) {
      flushPara();
      const ordered = /^\s*\d/.test(line);
      if (!list || list.ordered !== ordered) {
        flushList();
        list = { ordered, items: [] };
      }
      list.items.push(line.replace(BULLET, ""));
    } else {
      flushList();
      para.push(line);
    }
  }
  flushPara();
  flushList();
  return <div className="answer">{blocks}</div>;
}

// --- numbers -----------------------------------------------------------------------------------

/** CHF with enough decimals to show tiny per-request costs (CHF 0.00077), Swiss style. */
export function chf(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "–";
  const n = Number(value);
  if (n === 0) return "CHF 0";
  const digits = n < 0.01 ? 5 : n < 0.1 ? 3 : 2;
  return `CHF ${n.toFixed(digits)}`;
}

export function money(value: unknown): string {
  const n = Number(value);
  return Number.isFinite(n) ? `CHF ${n.toLocaleString("de-CH", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : String(value);
}

export function duration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "–";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** Clock time in the given IANA zone (the budget's zone), so it matches "today" on the ops page. */
export function time(iso: string, timeZone?: string): string {
  return new Date(iso).toLocaleTimeString("de-CH", { hour: "2-digit", minute: "2-digit", second: "2-digit", timeZone });
}
