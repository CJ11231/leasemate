import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { wakeApi } from "./api";
import "./index.css";

wakeApi();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
