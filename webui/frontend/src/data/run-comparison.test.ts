import { expect, it } from "vitest";
import type { Metric, ResultSummary } from "../types";
import { matchingCheckpointRatios } from "./run-comparison";

function metric(step: number): Metric {
  return {
    id: `inject_accuracy:checkpoint-${step}/evals:task_accuracy`, metric_name: "task_accuracy", label: {en: "Task accuracy", zh: "任务准确率"},
    phase: `checkpoint-${step}/evals`, source: `checkpoint-${step}/evals/inject_accuracy_SUMMARY.json`, evaluator: "inject_accuracy",
    protocol_version: "inject-v2", measurement_kind: "generation", scoring: "dataset-aware-substring-v1", unit: "ratio",
    category: "efficacy", direction: "higher", value: 0
  };
}

function run(...metrics: Metric[]): ResultSummary {
  return { id: "run", name: "run", path: "run", operation: "inject", evidence_level: "local_validation",
    status: "success", updated_at: 0, metadata: {}, metrics };
}

it("matches measured ratios from different final checkpoint folders with the same semantics, including zero", () => {
  const a = metric(1), b = metric(50);
  expect(matchingCheckpointRatios([run(a), run(b)])).toEqual([[a, b]]);
});

it("keeps ambiguous, missing, differently scored, and differently phased observations separate", () => {
  const a = metric(1), b = metric(50);
  for (const change of [
    {scoring: null}, {scoring: "exact"}, {protocol_version: "v3"}, {measurement_kind: "teacher_forced"},
    {phase: "post"}, {evaluator: "retention"}, {unit: "multiplier"}, {value: null}, {direction: "lower" as const}
  ]) {
    expect(matchingCheckpointRatios([run(a), run({...b, ...change})])).toEqual([]);
  }
  expect(matchingCheckpointRatios([run(a), run(b, b)])).toEqual([]);
});

import { bestRunIds, quickCompareSets, runComparisonCSV, runComparisonLaTeX, runMetricColumns, runModelName, sortRunResults, type RunComparisonData } from "./run-comparison";
import type { ResultDetail } from "../types";
const score = (id: string, value: number | null, unit = "ratio", direction: Metric["direction"] = "higher"): Metric => ({
  id, metric_name: id, label: {en: id, zh: id}, source: "eval/SUMMARY.json", category: "efficacy", direction, unit, value,
  phase: "post", protocol_version: "eval-v1", scoring: "exact", measurement_kind: "generation"
});
const record = (id: string, method: string, ...metrics: Metric[]): ResultDetail => ({...run(...metrics), id, name: method + " run", metadata: {method, model: "/cache/models--Qwen--Qwen2.5-3B-Instruct/snapshots/" + "a".repeat(40)},
  model_display: "Qwen2.5-3B-Instruct", quality_tier: "curated", timeline: [], files: []});
const compare = (comparable: boolean, ...results: ResultDetail[]): RunComparisonData => ({comparable, results, metric_ids: [...new Set(results.flatMap(run => run.metrics.map(metric => metric.id)))], fairness: {}, warnings: []});

it("exports raw zeros, missing values, units, provenance, escaped text, and no exploratory bold", () => {
  const comparison = compare(false, record("a", "Method_A", score("target", 0), score("NLL", 2.3, "nll", "lower")), record("b", 'B & "Q"', score("target", null), score("NLL", 1.1, "nll", "lower")));
  const csv = runComparisonCSV(comparison), tex = runComparisonLaTeX(comparison);
  expect(csv).toContain('"0","ratio","higher","eval/SUMMARY.json"');
  expect(csv).toContain('"","ratio","higher"'); expect(csv).toContain('"B & ""Q"""');
  expect(tex).toContain("Exploratory side-by-side comparison"); expect(tex).not.toContain("\\textbf");
  expect(tex).toContain("Method\\_A"); expect(tex).toContain("B \\&"); expect(tex).toContain("\\toprule"); expect(tex).toContain("---"); expect(tex).toContain("1.100 nll");
});
it("only ranks comparable finite matching units and honors lower/closest-zero directions", () => {
  const a = record("a", "A", score("nll", 2, "nll", "lower"), score("delta", -.1, "score", "closer_to_zero"));
  const b = record("b", "B", score("nll", 1, "nll", "lower"), score("delta", .3, "score", "closer_to_zero"));
  const comparison = compare(true, a, b), columns = runMetricColumns(comparison);
  expect(bestRunIds(comparison, columns[0])).toEqual(["b"]); expect(bestRunIds(comparison, columns[1])).toEqual(["a"]);
  expect(runComparisonLaTeX(comparison)).toContain("\\textbf{1.000 nll}");
  expect(bestRunIds({...comparison, comparable: false}, columns[0])).toEqual([]);
  b.metrics[0].unit = "score";
  expect(bestRunIds(comparison, runMetricColumns(comparison)[0])).toEqual([]);
});
it("builds instant groups from curated distinct methods, removes duplicates and never displays orphaned hashes", () => {
  const a = record("a", "WISE", score("target", .5)), b = record("b", "ROME", score("target", .7));
  const aux = {...record("c", "MEND", score("target", 1)), quality_tier: "auxiliary" as const};
  expect(quickCompareSets([a, b, {...a, id: "a2", updated_at: -1}, aux])[0].ids).toEqual(["a", "b"]);
  expect(quickCompareSets([a, aux])).toHaveLength(0);
  expect(runModelName({...a, model_display: undefined})).toBe("Qwen2.5-3B-Instruct");
  expect(runModelName({...a, model_display: undefined, metadata: {model: "b".repeat(40)}})).toBe("—");
});
it("aligns final-checkpoint protocols without assigning comparability, sorts missing values last", () => {
  const a = record("a", "A", {...metric(10), value: 0});
  const b = record("b", "B", {...metric(20), value: .8});
  const comparison = compare(false, a, b), columns = runMetricColumns(comparison);
  expect(columns).toHaveLength(1); expect(columns[0].shared).toBe(true);
  expect(runComparisonLaTeX(comparison)).not.toContain("\\textbf");
  expect(sortRunResults(comparison.results, columns, {id: columns[0].id, direction: "descending"}).map(run => run.id)).toEqual(["b", "a"]);
  const missing = record("c", "C", {...metric(10), value: null});
  const incomplete = compare(false, a, missing), incompleteColumns = runMetricColumns(incomplete);
  expect(sortRunResults(incomplete.results, incompleteColumns, {id: incompleteColumns[0].id, direction: "ascending"}).map(run => run.id)).toEqual(["a", "c"]);
});
it("does not rank context-only or unspecified-unit scalars even under matching run conditions", () => {
  const a = record("a", "A", score("diagnostic", 0, "score", "context"), score("unknown", 4, ""));
  const b = record("b", "B", score("diagnostic", 1, "score", "context"), score("unknown", 2, ""));
  const comparison = compare(true, a, b);
  for (const column of runMetricColumns(comparison)) expect(bestRunIds(comparison, column)).toEqual([]);
  expect(runComparisonLaTeX(comparison)).not.toContain("\\textbf");
});
