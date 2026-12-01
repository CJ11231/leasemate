import { useEffect, useState } from "react";

type Status = "checking" | "ok" | "down";

export default function App() {
  const [status, setStatus] = useState<Status>("checking");

  useEffect(() => {
    fetch("/api/health")
      .then((r) => setStatus(r.ok ? "ok" : "down"))
      .catch(() => setStatus("down"));
  }, []);

  return (
    <>
      <div className="banner">
        Fictional company with synthetic documents. Not affiliated with any real leasing provider.
      </div>
      <main>
        <h1>LeaseMate</h1>
        <p>Alpina Auto Leasing AG – AI leasing assistant</p>
        <p>
          Backend: <strong data-status={status}>{status}</strong>
        </p>
      </main>
    </>
  );
}
