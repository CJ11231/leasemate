import { useEffect, useRef, useState } from "react";
import { askChat, type AgentResult, type ChatErrorKind } from "../api";
import AnswerCard from "../components/AnswerCard";
import type { Strings } from "../i18n";

// The agent's own input limit (MAX_INPUT_CHARS). Longer text is still sent: the backend answers
// it politely and logs an input_too_long guardrail event.
const SOFT_LIMIT = 2000;
const HARD_LIMIT = 8000; // the API's hard backstop (MAX_MESSAGE_CHARS)

type Turn = {
  id: number;
  question: string;
  result?: AgentResult;
  error?: { kind: ChatErrorKind; retryAfterS?: number };
};

export default function Chat({ s }: { s: Strings }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(1);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    const id = nextId.current++;
    setTurns((t) => [...t, { id, question }]);
    setDraft("");
    setBusy(true);
    const response = await askChat(question);
    setTurns((t) =>
      t.map((turn) =>
        turn.id !== id
          ? turn
          : response.ok
            ? { ...turn, result: response.result }
            : { ...turn, error: { kind: response.kind, retryAfterS: response.retryAfterS } },
      ),
    );
    setBusy(false);
  }

  return (
    <div className="chat">
      {turns.length === 0 && (
        <section className="welcome">
          <p>{s.intro}</p>
          <p className="muted small">{s.languageHint}</p>
          <h4>{s.tryExample}</h4>
          <div className="examples">
            {s.examples.map((q) => (
              <button key={q} type="button" className="chip" onClick={() => send(q)} disabled={busy}>
                {q}
              </button>
            ))}
          </div>
        </section>
      )}

      <div className="turns">
        {turns.map((turn) => (
          <div key={turn.id} className="turn">
            <div className="msg msg-user">
              <span className="who">{s.you}</span>
              <p>{turn.question}</p>
            </div>
            <div className="msg msg-bot">
              <span className="who">{s.assistant}</span>
              {turn.result && <AnswerCard result={turn.result} s={s} />}
              {turn.error && (
                <div className="notice" role="alert">
                  {s.errors[turn.error.kind]}
                  {turn.error.kind === "rate_limited" && turn.error.retryAfterS
                    ? " " + s.errors.retryIn(turn.error.retryAfterS)
                    : ""}
                </div>
              )}
              {!turn.result && !turn.error && <Thinking s={s} />}
            </div>
          </div>
        ))}
        <div ref={endRef} />
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          void send(draft);
        }}
      >
        <textarea
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              void send(draft);
            }
          }}
          placeholder={s.placeholder}
          maxLength={HARD_LIMIT}
          rows={2}
          aria-label={s.placeholder}
        />
        <div className="composer-side">
          <span className={draft.length > SOFT_LIMIT ? "counter over" : "counter"}>
            {draft.length} / {SOFT_LIMIT}
          </span>
          <button type="submit" className="primary" disabled={busy || !draft.trim()}>
            {s.send}
          </button>
        </div>
      </form>
    </div>
  );
}

// After a few seconds without an answer, say why: usually the sleeping demo server waking up.
const SLOW_AFTER_MS = 8000;

function Thinking({ s }: { s: Strings }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    return () => clearTimeout(timer);
  }, []);
  return (
    <p className="thinking" aria-live="polite">
      <span className="dots" aria-hidden="true" /> {s.thinking}
      {slow && <span className="muted small waking">{s.waking}</span>}
    </p>
  );
}
