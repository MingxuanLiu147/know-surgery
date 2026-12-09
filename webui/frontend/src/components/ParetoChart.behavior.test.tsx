// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { ParetoChart, type ParetoMetric } from "./ParetoChart";
import { I18nProvider } from "../i18n";
vi.mock("recharts", () => ({
  ResponsiveContainer: ({children}: {children: ReactNode}) => <div>{children}</div>, ScatterChart: ({children}: {children: ReactNode}) => <div>{children}</div>,
  CartesianGrid: () => null, Tooltip: () => null,
  XAxis: ({domain, tickFormatter}: {domain: number[]; tickFormatter: (n: number) => string}) => <span data-axis="x">{domain.map(tickFormatter).join(" ")}</span>,
  YAxis: ({domain, tickFormatter}: {domain: number[]; tickFormatter: (n: number) => string}) => <span data-axis="y">{domain.map(tickFormatter).join(" ")}</span>,
  ReferenceArea: () => <span data-ideal="true">Ideal region</span>, Scatter: ({line}: {line?: unknown}) => <span data-frontier={!!line} />
}));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const container = document.createElement("div"), root = createRoot(container);
afterEach(() => act(() => root.render(null)));
const metric: ParetoMetric = {id: "x", label: {en: "Locality", zh: "局部性"}, definition: {en: "", zh: ""}, direction: "up", group: "retention"};
const rows = [{method: "A", role: "updated", metrics: {x: 1, y: .8}}, {method: "B", role: "updated", metrics: {x: .9, y: 1}}];
it("renders objective points but no ideal area, frontier or ranking text for exploratory comparisons", () => {
  act(() => root.render(<I18nProvider><ParetoChart rows={rows} xMetric={metric} yMetric={{...metric, id: "y"}} comparable={false} /></I18nProvider>));
  expect(container.querySelector('[data-ideal]')).toBeNull(); expect(container.querySelector('[data-frontier="true"]')).toBeNull(); expect(container.textContent).not.toContain("Pareto-optimal");
  expect(container.textContent).toContain("coordinates are shown without ranking"); expect(container.querySelector('[data-axis="x"]')?.textContent).toContain("100%"); expect(container.textContent).not.toContain("103%");
});
it("disables ideal/frontier for context-only metrics, preserving their actual scalar units", () => {
  act(() => root.render(<I18nProvider><ParetoChart rows={rows} xMetric={{...metric, unit: "seconds", direction: "context"}} yMetric={{...metric, id: "y", unit: "nll"}} /></I18nProvider>));
  expect(container.querySelector('[data-ideal]')).toBeNull(); expect(container.querySelector('[data-frontier="true"]')).toBeNull();
  expect(container.querySelector('[data-axis="x"]')?.textContent).toContain(" s"); expect(container.querySelector('[data-axis="y"]')?.textContent).toContain("NLL");
});
