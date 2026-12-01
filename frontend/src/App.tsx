import { useEffect, useState } from "react";
import { initialLang, saveLang, STRINGS, type Lang } from "./i18n";
import Chat from "./pages/Chat";
import Evals from "./pages/Evals";
import Ops from "./pages/Ops";

// Three pages, so hash routing is enough: no router dependency, and it works on any static host.
type Page = "chat" | "evals" | "ops";

function pageFromHash(): Page {
  const h = window.location.hash.replace(/^#\/?/, "");
  return h === "evals" || h === "ops" ? h : "chat";
}

export default function App() {
  const [page, setPage] = useState<Page>(pageFromHash);
  const [lang, setLang] = useState<Lang>(initialLang);
  const s = STRINGS[lang];

  useEffect(() => {
    const onHash = () => {
      setPage(pageFromHash());
      window.scrollTo(0, 0); // a new page starts at its top, not at the old page's scroll position
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    saveLang(lang);
  }, [lang]);

  const pages: Page[] = ["chat", "evals", "ops"];

  return (
    <>
      <div className="banner" role="note" title={s.disclaimer}>
        <span className="banner-full">{s.disclaimer}</span>
        {/* Narrow screens: one line; the full sentence stays in the title and the README. */}
        <span className="banner-short">{s.disclaimerShort}</span>
      </div>
      <header className="topbar">
        <div className="topbar-inner">
          <a href="#/" className="brand">
            <span className="brand-name">LeaseMate</span>
            <span className="brand-sub">{s.tagline}</span>
          </a>
          <nav className="nav">
            {pages.map((p) => (
              <a key={p} href={`#/${p === "chat" ? "" : p}`} aria-current={page === p ? "page" : undefined}>
                {s.nav[p]}
              </a>
            ))}
          </nav>
          <div className="lang-toggle" role="group" aria-label="Sprache / Language">
            {(["de", "en"] as const).map((l) => (
              <button key={l} type="button" aria-pressed={lang === l} onClick={() => setLang(l)}>
                {l.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
      </header>
      <main className={page === "chat" ? "main main-narrow" : "main"}>
        {/* Hidden, not unmounted: the conversation survives a visit to the other pages. */}
        <div hidden={page !== "chat"}>
          <Chat s={s} />
        </div>
        {page === "evals" && <Evals lang={lang} />}
        {page === "ops" && <Ops s={s} />}
      </main>
    </>
  );
}
