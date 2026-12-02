import { METRICS, REPORT_URL, STEPS } from "../evalData";
import type { Lang } from "../i18n";

const TEXT = {
  de: {
    title: "Evaluation",
    kicker: "Alle Checks bestanden",
    summary:
      "Der Assistent besteht alle regelbasierten Checks in 99.1 % von 108 Testläufen, nach 87.0 % zu Beginn. Den grössten Sprung brachte ein Bug-Fix im Agent-Loop, den erst die Evaluation sichtbar machte, nicht das Feintuning des Prompts.",
    details: "Details: wie die Evaluation den Bug fand",
    method:
      "36 Testfälle × 3 Durchläufe pro Konfiguration gegen das echte Modell (Claude Haiku 5.5), bewertet mit regelbasierten Checks: Fakten, Zitate, Tool-Aufrufe, Ablehnungen, Zahlen-Grounding, Sprache. Ein kompletter Lauf kostet rund USD 0.10.",
    steps: "Schritt für Schritt",
    cols: { step: "Schritt", change: "Änderung", pass: "Alle Checks", cost: "Kosten Lauf" },
    noise:
      "Schritte 4 und 4′ sind dieselbe Konfiguration. Ihr Unterschied (2 von 108 Durchläufen) ist zufällige Streuung, keine Verbesserung. Der Loop-Fix (+8.3 Prozentpunkte) ist es nicht.",
    production:
      "Schritt 5 ist, was die Live-Demo ausführt: derselbe Code mit neuem Firmennamen und einem kleineren Embedding-Modell (int8 ONNX, passt in 512 MB; gleiche Suchtreffer wie torch). 98.1 % liegt einen Durchlauf unter Schritt 4′, also innerhalb der Streuung. Die zwei Fehler: eine englische Frage auf Deutsch beantwortet, und eine korrekte Antwort mit zusätzlicher Übergabe.",
    metrics: "Kennzahlen vorher → nachher",
    metricCols: { metric: "Kennzahl", before: "Schritt 1", after: "Schritt 4′" },
    storyTitle: "Der Fund: ein Bug im Agent-Loop, nicht im Prompt",
    story: [
      "Prompt v3 sollte das Modell sagen lassen, dass ein Thema nicht abgedeckt ist, bevor es an eine Beratungsperson übergibt. Das half kaum (0/6 → 2/6), und die Faktentreue sank um 5 Punkte: Viele Übergabe-Antworten enthielten nur noch die Kontaktdaten.",
      "Ein Diagnose-Lauf (4 Übergabe-Fälle × 3, USD 0.017) zeichnete den Text auf, den das Modell im selben Schritt wie einen Tool-Aufruf schreibt. In allen 12 Läufen stand die eigentliche Erklärung (\"Dazu enthalten unsere Unterlagen keine Angaben.\", die CHF 300 mit Quelle) neben dem Aufruf von handoff_to_advisor. In 10 von 12 enthielt der letzte Schritt nur die Kontaktdaten.",
      "Ursache: Der Agent-Loop (loop.py) übernahm nur den Text des letzten Schritts und warf die richtige Antwort weg. Kein Prompt hätte das beheben können.",
      "Fix: Text aus dem Übergabe-Schritt eröffnet jetzt die Antwort und durchläuft dieselben Output-Guardrails (Zahlen-Grounding, Zitate, Scope). Ergebnis: +8.3 Punkte (87.0 % → 95.4 %), \"nicht abgedeckt\" 6/6, Zitate 100 %. Die Namens-Schwärzung behob danach die Anrede mit Namen (\"Guten Tag, Frau Meier\"), die der Prompt allein nicht verhinderte.",
    ],
    next: "Verbleibende Fehler: englische Fragen, die (teilweise) auf Deutsch beantwortet werden. Das ist die nächste Verbesserung.",
    report: "Vollständiger Bericht (evals/report.md)",
  },
  en: {
    title: "Evaluation",
    kicker: "All checks passing",
    summary:
      "The assistant passes every rule-based check in 99.1 % of 108 test runs, up from 87.0 % at the start. The biggest gain came from a bug fix in the agent loop that only the eval exposed, not from prompt tuning.",
    details: "Details: how the eval found the bug",
    method:
      "36 test cases × 3 runs per configuration against the real model (Claude Haiku 5.5), scored with rule-based checks: facts, citations, tool calls, refusals, number grounding, language. A full run costs about USD 0.10.",
    steps: "Step by step",
    cols: { step: "Step", change: "Change", pass: "All checks", cost: "Run cost" },
    noise:
      "Steps 4 and 4′ are the same configuration. Their difference (2 of 108 runs) is run-to-run variation, not an improvement. The loop fix (+8.3 percentage points) is not noise.",
    production:
      "Step 5 is what the live demo runs: the same code with the new company name and a smaller embedding model (int8 ONNX, fits in 512 MB; same search results as torch). 98.1 % is one run below step 4′, within the variation. The two failures: an English question answered in German, and a correct answer followed by an extra handoff.",
    metrics: "Key metrics before → after",
    metricCols: { metric: "Metric", before: "Step 1", after: "Step 4′" },
    storyTitle: "The finding: a bug in the agent loop, not in the prompt",
    story: [
      "Prompt v3 told the model to say a topic is not covered before handing over to an advisor. It barely helped (0/6 → 2/6), and fact accuracy fell by 5 points: many handoff answers held only the contact details.",
      "A diagnostic run (4 handoff cases × 3, USD 0.017) recorded the text the model writes in the same turn as a tool call. In all 12 runs the real explanation (\"Dazu enthalten unsere Unterlagen keine Angaben.\", the CHF 300 with its source) was written next to the handoff_to_advisor call. In 10 of 12 the final turn held only the contact details.",
      "Cause: the agent loop (loop.py) kept only the final turn's text and threw the real answer away. No prompt could have fixed that.",
      "Fix: text from the handoff turn now opens the answer and passes the same output guardrails (number grounding, citations, scope). Result: +8.3 points (87.0 % → 95.4 %), \"not covered\" 6/6, citations 100 %. Name redaction then removed the greeting by name (\"Guten Tag, Frau Meier\") that the prompt alone did not prevent.",
    ],
    next: "Remaining failures: English questions answered (partly) in German. That is the next improvement.",
    report: "Full report (evals/report.md)",
  },
};

export default function Evals({ lang }: { lang: Lang }) {
  const t = TEXT[lang];
  const first = STEPS[0];
  const last = STEPS.find((step) => step.headline) ?? STEPS[STEPS.length - 1];
  return (
    <div className="page evals">
      <h2>{t.title}</h2>

      <section className="hero">
        <div className="hero-figure">
          <span className="hero-before">{first.pass.toFixed(1)} %</span>
          <span className="hero-arrow" aria-hidden="true">
            →
          </span>
          <span className="hero-after">{last.pass.toFixed(1)} %</span>
        </div>
        <div className="hero-label">{t.kicker}</div>
        <p className="hero-summary">{t.summary}</p>
        <p className="muted small">{t.method}</p>
      </section>

      <h3 className="section-title">{t.steps}</h3>
      <div className="table-wrap">
        <table className="data steps">
          <thead>
            <tr>
              <th>{t.cols.step}</th>
              <th>{t.cols.change}</th>
              <th className="pass-col">{t.cols.pass}</th>
              <th className="num">{t.cols.cost}</th>
            </tr>
          </thead>
          <tbody>
            {STEPS.map((step) => (
              <tr key={step.step} className={step.rerun || step.production ? "rerun" : undefined}>
                <td className="nowrap">{step.step}</td>
                <td>{step.change[lang]}</td>
                <td className="pass-col" title={`${step.passed}/108`}>
                  <div className="pass-cell">
                    <span className="bar-track">
                      <span className="bar-fill" style={{ width: `${step.pass}%` }} />
                    </span>
                    <span className="bar-value">{step.pass.toFixed(1)} %</span>
                  </div>
                </td>
                <td className="num nowrap">USD {step.costUsd}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">{t.noise}</p>
      <p className="muted small">{t.production}</p>

      <details className="story-details">
        <summary>{t.details}</summary>
        <div className="story-body">
          <h3>{t.storyTitle}</h3>
          <ol className="story">
            {t.story.map((p, i) => (
              <li key={i}>{p}</li>
            ))}
          </ol>
          <p className="muted">{t.next}</p>
        </div>
      </details>

      <h3 className="section-title">{t.metrics}</h3>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th>{t.metricCols.metric}</th>
              <th className="num">{t.metricCols.before}</th>
              <th className="num">{t.metricCols.after}</th>
            </tr>
          </thead>
          <tbody>
            {METRICS.map((m) => (
              <tr key={m.name.en}>
                <td>{m.name[lang]}</td>
                <td className="num nowrap">{m.before}</td>
                <td className="num nowrap">
                  <strong>{m.after}</strong>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p>
        <a href={REPORT_URL} target="_blank" rel="noreferrer">
          {t.report} ↗
        </a>
      </p>
    </div>
  );
}
