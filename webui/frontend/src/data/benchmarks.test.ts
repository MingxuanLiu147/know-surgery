import { expect, it } from "vitest";
import { benchmarkCSV, benchmarks } from "./benchmarks";

it("exports percentages without converting absent measurements to zero or dropping baselines", () => {
  const benchmark = benchmarks.find(item => item.id === "wikidyk")!;
  const csv = benchmarkCSV(benchmark, [benchmark.rows[0], { method: "Missing", role: "updated", metrics: { acquisition: null, generalization: 0, retention: null } }]);
  expect(csv).toContain('"Original","baseline"');
  expect(csv.split("\r\n")[1]).toMatch(/,"100"$/);
  expect(csv.split("\r\n")[2]).toMatch(/,"","0",""$/);
});
it("keeps the forget and retain directions distinct across all multimodal metrics", () => {
  const benchmark = benchmarks.find(item => item.id === "mllmu")!;
  expect(benchmark.metrics.filter(metric => metric.group === "target").map(metric => metric.direction)).toEqual(["down", "down", "down"]);
  expect(benchmark.metrics.filter(metric => metric.group === "retention").map(metric => metric.direction)).toEqual(["up", "up", "up"]);
  expect(benchmark.rows.find(row => row.method === "RetainFT")!.role).toBe("reference");
});

import { benchmarkLaTeX, bestMethodMetricValues, computeParetoFrontier, isBestMetric, sortBenchmarkRows, type BenchmarkRow } from "./benchmarks";
const example = benchmarks[0];
const row = (method: string, x: number | null, y: number | null, role = "updated"): BenchmarkRow => ({ method, role, metrics: { locality: x, reliability: y } });
it("finds strict non-dominated methods, retaining ties and excluding references/missing data", () => {
  const rows = [row("dominated", .6, .6), row("A", .7, .9), row("B", .9, .7), row("tie", .7, .9), row("base", 1, 1, "baseline"), row("ref", 1, 1, "reference"), row("missing", null, 1)];
  expect(computeParetoFrontier(rows, example.metrics[2], example.metrics[0]).map(r => r.method)).toEqual(["A", "tie", "B"]);
});
it("uses the lower forget score as the preferred Pareto direction", () => {
  expect(computeParetoFrontier([row("A", .8, .1), row("B", .7, .2), row("C", .9, .3)], example.metrics[2], { ...example.metrics[0], direction: "down" }).map(r => r.method)).toEqual(["A", "C"]);
});
it("detects tied method best values without awarding a baseline", () => {
  const rows = [row("A", .8, .7), row("B", .8 + 1e-10, 0), row("base", 1, 1, "baseline")];
  const best = bestMethodMetricValues(example, rows);
  expect(isBestMetric(rows[0], "locality", best)).toBe(true);
  expect(isBestMetric(rows[1], "locality", best)).toBe(true);
  expect(isBestMetric(rows[2], "locality", best)).toBe(false);
  expect(best.generalization).toBeNull();
});
it("sorts recorded zero correctly and always leaves missing values last", () => {
  const rows = [row("missing", null, null), row("high", .9, 1), row("zero", 0, 0)];
  expect(sortBenchmarkRows(rows, { id: "locality", direction: "ascending" }).map(r => r.method)).toEqual(["zero", "high", "missing"]);
  expect(sortBenchmarkRows(rows, null)).toBe(rows);
});
it("exports booktabs with escaped metadata, missing values and bold method bests", () => {
  const latex = benchmarkLaTeX({ ...example, model: "Qwen_2 & #1%" }, [row("Base", 1, 1, "baseline"), row("Method_A", .9, 0), row("Missing", null, null)]);
  expect(latex).toContain("\\begin{table}[t]"); expect(latex).toContain("\\toprule"); expect(latex).toContain("$\\uparrow$");
  expect(latex).toContain("Qwen\\_2 \\& \\#1\\%"); expect(latex).toContain("Method\\_A");
  expect(latex).toContain("\\textbf{0.00\\%}"); expect(latex).toContain("---"); expect(latex).not.toContain("\\textbf{100.00");
  expect(latex).toContain("Seed 42"); expect(latex).toContain(example.snapshot);
});
