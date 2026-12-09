import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/layout.css";
import "./styles/workbench.css";
import "./styles/configuration.css";
import "./styles/evidence.css";
import "./styles/upload.css";
import "./styles/runs.css";
import "./styles/extensions.css";
import "./styles/recipe-picker.css";
import "./styles/responsive.css";
import "./styles/workflow.css";
import "./styles/registry-controls.css";
import "./styles/playground.css";
import "./styles/compact.css";
import "./styles/motion.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
