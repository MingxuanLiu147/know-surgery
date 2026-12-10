// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { Compare } from "./Compare";
import { I18nProvider } from "../i18n";
import { api } from "../api";
import type { Metric, ResultDetail } from "../types";

vi.mock("../api", () => ({api: {results: vi.fn(), compare: vi.fn()}}));
vi.mock("../components/CaseInspector", () => ({CaseInspector: () => <div>Saved per-example outputs</div>}));
vi.mock("../components/MetricComparisonChart", () => ({MetricComparisonChart: ({measures}: {measures: {id: string; bestIds?: string[]}[]}) => <div data-chart="facets">{measures.map(measure => <span key={measure.id}>{measure.bestIds?.length ? "Best" : "Measured"}</span>)}</div>}));
vi.mock("../components/ParetoChart", () => ({ParetoChart: ({comparable}: {comparable: boolean}) => <div data-chart="pareto" data-ranked={comparable}>Recorded coordinates</div>}));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const container = document.createElement("div"); document.body.append(container);
const root = createRoot(container);
afterEach(() => { act(() => root.render(null)); vi.clearAllMocks(); localStorage.clear(); });
const metric = (id: string, value: number, category: Metric["category"] = "efficacy", unit = "ratio"): Metric => ({id, value, unit, direction: unit === "nll" ? "lower" : "higher", category, label: {en: id, zh: id}, source: "eval.json", protocol_version: "v1", scoring: "exact", measurement_kind: "generation"});
const run = (id: string, quality_tier: "curated" | "auxiliary" = "curated"): ResultDetail => ({id, name: `Saved ${id}`, path: `saves/edit/${id}`, operation: "edit", evidence_level: "local_validation", status: "success", updated_at: 0,
  model_display: "Qwen2.5-3B", modality: "text", quality_tier, metadata: {method: id, model: "Qwen2.5-3B"}, metrics: [metric("Target", .8), metric("Locality", .9, "side_effect")], files: [], timeline: []});
const click = async (text: string) => {
  const button = [...container.querySelectorAll("button")].find(button => button.textContent?.trim() === text);
  expect(button, text).toBeTruthy(); await act(async () => button!.click());
};
async function render(runs: ResultDetail[], comparable = false) {
  vi.mocked(api.results).mockResolvedValue({results: runs});
  vi.mocked(api.compare).mockImplementation(async ids => ({comparable, results: runs.filter(run => ids.includes(run.id)), metric_ids: ["Target", "Locality"], fairness: {model: {known: true, equal: true, values: runs.map(() => "Qwen")}}, warnings: []}));
  await act(async () => root.render(<MemoryRouter initialEntries={["/compare?view=runs"]}><I18nProvider><Compare /></I18nProvider></MemoryRouter>));
}
it("filters auxiliary records, launches a quick group and preserves sources plus case inspection across all three views", async () => {
  await render([run("WISE"), run("ROME"), run("Diagnostic", "auxiliary")]);
  expect(container.querySelectorAll(".quick-compare-sets")).toHaveLength(1);
  expect(container.querySelectorAll(".result-pick")).toHaveLength(2);
  await act(async () => (container.querySelector(".auxiliary-toggle input") as HTMLInputElement).click());
  expect(container.querySelectorAll(".result-pick")).toHaveLength(3);
  await act(async () => (container.querySelector(".quick-compare-sets button") as HTMLButtonElement).click());
  expect(api.compare).toHaveBeenCalledWith(["WISE", "ROME"]);
  expect(container.querySelector('[data-chart="facets"]')).not.toBeNull();
  expect(container.querySelector(".best-badge")).toBeNull();
  await click("Trade-off"); expect(container.querySelector('[data-chart="pareto"]')?.getAttribute("data-ranked")).toBe("false");
  await click("Table"); expect(container.querySelectorAll(".run-data-table tbody tr")).toHaveLength(2);
  expect(container.querySelector(".best-badge")).toBeNull();
  expect(container.textContent).toContain("View comparison conditions"); expect(container.textContent).toContain("All measurements and sources"); expect(container.textContent).toContain("Saved per-example outputs");
});
it("shows paired charts for more than three runs and sorts/exports without exploratory ranking", async () => {
  const records = ["A", "B", "C", "D"].map((id, i) => { const record = run(id); record.metrics[0] = metric("Target", i, "efficacy", "nll"); return record; });
  const clipboard = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", {configurable: true, value: {writeText: clipboard}});
  await render(records); await act(async () => (container.querySelector(".quick-compare-sets button") as HTMLButtonElement).click());
  expect(container.querySelectorAll(".run-chart-table tbody tr")).toHaveLength(4);
  expect(container.textContent).toContain("0 – 3 NLL");
  await click("Table"); const sort = container.querySelector(".run-data-table .metric-sort") as HTMLButtonElement;
  await act(async () => sort.click()); expect(sort.closest("th")?.getAttribute("aria-sort")).toBe("descending");
  expect(container.querySelector(".run-data-table tbody th")?.textContent).toContain("D");
  await click("LaTeX"); expect(clipboard.mock.calls[0][0]).toContain("Exploratory side-by-side comparison"); expect(clipboard.mock.calls[0][0]).not.toContain("\\textbf");
});
it("awards best values and the Pareto frontier only after the backend declares a comparable result", async () => {
  await render([run("A"), run("B")], true); await act(async () => (container.querySelector(".quick-compare-sets button") as HTMLButtonElement).click());
  expect(container.querySelector('[data-chart="facets"]')?.textContent).toContain("Best");
  await click("Trade-off"); expect(container.querySelector('[data-chart="pareto"]')?.getAttribute("data-ranked")).toBe("true");
  await click("Table"); expect(container.querySelectorAll(".best-badge")).toHaveLength(4);
});

it("uses stable warning codes and exposes the first mismatch and both run names before expanding", async () => {
  localStorage.setItem("know-surgery-language", "zh");
  const records = [run("A"), run("B")];
  await render(records);
  vi.mocked(api.compare).mockResolvedValue({
    comparable: false, results: records, metric_ids: ["Target"],
    fairness: {seed: {known: true, equal: false, values: [1, 2]}},
    warnings: ["Backend wording may change"], warning_codes: ["comparison_settings_incomplete_or_different"]
  });
  await act(async () => container.querySelector<HTMLButtonElement>(".quick-compare-sets button")!.click());
  const banner = container.querySelector(".fairness-banner")!;
  expect(banner.textContent).toContain("首项差异 · 随机种子");
  for (const r of records) expect(banner.textContent).toContain(r.name);
  expect(container.querySelector(".comparison-notes")?.textContent).toContain("一致的比较条件");
});
