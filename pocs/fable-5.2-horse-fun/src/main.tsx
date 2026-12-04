import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./app.css";

const mount = document.getElementById("root");
if (!mount) throw new Error("root element is missing");

createRoot(mount).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
