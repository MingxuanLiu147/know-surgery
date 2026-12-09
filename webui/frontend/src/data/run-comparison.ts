import type { Metric, ResultSummary } from "../types";

/** Compare the same evaluator at each run's saved final checkpoint. The checkpoint
 *  number is a storage location. Distinct evaluator phases and scoring remain separate. */
export function matchingCheckpointRatios(results: ResultSummary[]): Metric[][] {
  if (results.length < 2) return [];
  const byRun = results.map(run => {
    const groups = new Map<string, Metric[]>();
    for (const metric of run.metrics) {
      if (!metric.phase?.match(/^checkpoint-\d+\/evals$/) || !metric.source.startsWith(metric.phase + "/") ||
          !metric.evaluator || !metric.metric_name || !metric.protocol_version || !metric.measurement_kind || !metric.scoring ||
          metric.unit !== "ratio" || !["efficacy", "side_effect"].includes(metric.category) ||
          metric.value == null || !Number.isFinite(metric.value) || metric.value < 0) continue;
      const key = JSON.stringify([metric.evaluator, metric.metric_name, metric.protocol_version, metric.measurement_kind, metric.scoring, metric.direction]);
      groups.set(key, [...(groups.get(key) || []), metric]);
    }
    return groups;
  });
  const matches: Metric[][] = [];
  for (const key of byRun[0].keys()) {
    const readings = byRun.map(groups => groups.get(key));
    if (readings.every(items => items?.length === 1)) matches.push(readings.map(items => items![0]));
  }
  return matches;
}

export interface RunComparisonData {
  comparable: boolean;
  fairness: Record<string, { values: unknown[]; known: boolean; equal: boolean }>;
  warnings: string[];
  warning_codes?: string[];
  comparison_basis?: string;
  metric_alignment?: Record<string, { values?: unknown[]; known: boolean; equal: boolean }>;
  metric_ids: string[];
  results: import("../types").ResultDetail[];
}
export interface RunMetricColumn {
  id: string;
  metric: Metric;
  readings: Record<string, Metric | undefined>;
  shared: boolean;
  compatible: boolean;
}
export type RunSort = { id: string; direction: "descending" | "ascending" } | null;
const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

export function runMethodName(run: ResultSummary): string {
  const method = run.metadata.method || run.metadata.trainer;
  const name = (typeof method === "string" ? method.split("/").at(-1)! : run.name)
    .replace(/_?official$/i, "").replace(/(?:Merge)?Editor$/, "");
  if (["InjectTrainer", "BaseTrainer", "full_ft"].includes(name)) return "FT";
  return name.replace(/Trainer$/, "");
}
/** Older API responses still get a readable name, never an orphaned snapshot hash. */
export function runModelName(run: ResultSummary): string {
  if (run.model_display && !/^[a-f\d]{32,64}$/i.test(run.model_display)) return run.model_display;
  const value = typeof run.metadata.model === "string" ? run.metadata.model : "";
  const hub = value.match(/models--[^/]+?--([^/]+)(?:\/|$)/);
  if (hub) return hub[1];
  const parts = value.split("/").filter(Boolean);
  const snapshot = parts.indexOf("snapshots");
  const name = snapshot > 0 ? parts[snapshot - 1] : parts.at(-1);
  return name && !/^[a-f\d]{32,64}$/i.test(name) ? name : "—";
}
export function runLabels(results: ResultSummary[]): Record<string, string> {
  const methods = results.map(runMethodName);
  return Object.fromEntries(results.map((run, i) => [run.id, methods.filter(method => method === methods[i]).length > 1
    ? `${methods[i]} · ${String.fromCharCode(65 + i)}` : methods[i]]));
}

/** Keep evaluator phases separate; only unify a final-checkpoint alias when its full
 * protocol matches and there is exactly one candidate per run. Never grant ranking. */
export function runMetricColumns(comparison: RunComparisonData): RunMetricColumn[] {
  const results = comparison.results;
  const ids = [...new Set([...comparison.metric_ids, ...results.flatMap(run => run.metrics.map(metric => metric.id))])];
  const columns: RunMetricColumn[] = ids.map(id => {
    const readings = Object.fromEntries(results.map(run => [run.id, run.metrics.find(metric => metric.id === id)]));
    const metrics = Object.values(readings).filter((metric): metric is Metric => !!metric);
    const metric = metrics[0];
    if (!metric) return null;
    const shared = metrics.length === results.length && metrics.every(item => finite(item.value));
    const compatible = shared && !!metric.unit && metrics.every(item => item.unit === metric.unit && item.direction === metric.direction);
    return { id, metric, readings, shared, compatible };
  }).filter((column): column is RunMetricColumn => !!column);
  for (const matches of matchingCheckpointRatios(results)) {
    const matchedIds = matches.map(metric => metric.id);
    if (new Set(matchedIds).size <= 1) continue;
    // Do not combine a name that also identifies another observation in the same run.
    const indexes = columns.flatMap((column, index) => matchedIds.includes(column.id) ? [index] : []);
    if (indexes.some(index => Object.values(columns[index].readings).filter(Boolean).length > 1)) continue;
    const column = { id: matches[0].id, metric: matches[0], shared: true, compatible: true,
      readings: Object.fromEntries(results.map((run, i) => [run.id, matches[i]])) };
    indexes.sort((a, b) => b - a).forEach(index => columns.splice(index, 1));
    columns.push(column);
  }
  return columns;
}
export function sortRunResults(results: ResultSummary[], columns: RunMetricColumn[], sort: RunSort): ResultSummary[] {
  const column = sort && columns.find(item => item.id === sort.id);
  if (!column || !sort) return results;
  return [...results].sort((a, b) => {
    const av = column.readings[a.id]?.value, bv = column.readings[b.id]?.value;
    if (!finite(av)) return finite(bv) ? 1 : 0;
    if (!finite(bv)) return -1;
    return (av - bv) * (sort.direction === "ascending" ? 1 : -1);
  });
}
export function bestRunIds(comparison: RunComparisonData, column: RunMetricColumn): string[] {
  if (!comparison.comparable || !column.compatible || column.metric.direction === "context") return [];
  const values = comparison.results.map(run => ({id: run.id, value: column.readings[run.id]?.value}));
  if (!values.every(item => finite(item.value))) return [];
  const score = (value: number) => column.metric.direction === "closer_to_zero" ? -Math.abs(value)
    : column.metric.direction === "lower" ? -value : value;
  const best = Math.max(...values.map(item => score(item.value!)));
  return values.filter(item => Math.abs(score(item.value!) - best) <= 1e-9).map(item => item.id);
}
export function quickCompareSets(results: ResultSummary[]): Array<{ id: string; model: string; operation: ResultSummary["operation"]; methods: string[]; ids: string[] }> {
  const groups = new Map<string, ResultSummary[]>();
  for (const result of results.filter(run => run.quality_tier === "curated")) {
    const model = runModelName(result);
    if (model === "—" || /^(base[_-]?model|model|unknown|checkpoint(?:-\d+)?)$/i.test(model)) continue;
    if (/^(original|baseline|reference)$/i.test(runMethodName(result))) continue;
    const dataset = typeof result.metadata.dataset === "string" ? result.metadata.dataset : Array.isArray(result.metadata.dataset) ? JSON.stringify([...result.metadata.dataset].sort()) : "";
    const key = JSON.stringify([result.operation, model, result.modality || "text", dataset]);
    groups.set(key, [...(groups.get(key) || []), result]);
  }
  const sets = [...groups.entries()].flatMap(([id, runs]) => {
    const methods = new Map<string, ResultSummary>();
    for (const run of [...runs].sort((a, b) => b.updated_at - a.updated_at)) {
      if (!methods.has(runMethodName(run))) methods.set(runMethodName(run), run);
    }
    if (methods.size < 2) return [];
    const selected = [...methods.values()].slice(0, 12);
    return [{ id, model: runModelName(selected[0]), operation: selected[0].operation, methods: selected.map(runMethodName), ids: selected.map(run => run.id) }];
  }).sort((a, b) => Number(/^gpt2$/i.test(a.model)) - Number(/^gpt2$/i.test(b.model)) || b.ids.length - a.ids.length);
  const diversity = sets.filter((set, index) => sets.findIndex(other => other.operation === set.operation) === index);
  return [...diversity, ...sets.filter(set => !diversity.includes(set))].slice(0, 4);
}

const escapeTeX = (value: string): string => value.replace(/[\\%_&#${}~^]/g, character => ({
  "\\": "\\textbackslash{}", "%": "\\%", "_": "\\_", "&": "\\&", "#": "\\#", "$": "\\$", "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}"
})[character]!);
/** CSV keeps raw values, units and source filenames; unknown values stay blank. */
export function runComparisonCSV(comparison: RunComparisonData, results: ResultSummary[] = comparison.results): string {
  const columns = runMetricColumns(comparison);
  const quote = (value: unknown) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const header = ["run_id", "run", "method", "model", "operation", "modality", "comparable",
    ...columns.flatMap(column => [column.id, `${column.id}:unit`, `${column.id}:direction`, `${column.id}:source`])];
  return [header, ...results.map(run => [run.id, run.name, runMethodName(run), runModelName(run), run.operation, run.modality || "text", comparison.comparable,
    ...columns.flatMap(column => { const metric = column.readings[run.id];
      return [finite(metric?.value) ? metric!.value : null, metric?.unit, metric?.direction, metric?.source]; })])]
    .map(row => row.map(quote).join(",")).join("\r\n");
}
/** A booktabs export with strict evidence gating: exploratory comparisons have no bold values. */
export function runComparisonLaTeX(comparison: RunComparisonData, results: ResultSummary[] = comparison.results): string {
  const columns = runMetricColumns(comparison);
  const labels = runLabels(results);
  const format = (metric: Metric | undefined) => {
    if (!finite(metric?.value)) return "---";
    if (metric!.unit === "ratio") return `${(metric!.value! * 100).toFixed(2)}\\%`;
    const unit = metric!.unit === "seconds" ? " s" : metric!.unit === "multiplier" ? "$\\times$" : metric!.unit && !["score", "count", "number"].includes(metric!.unit) ? ` ${escapeTeX(metric!.unit)}` : "";
    return `${metric!.value!.toFixed(3)}${unit}`;
  };
  const best = new Map(columns.map(column => [column.id, bestRunIds(comparison, column)]));
  const row = (run: ResultSummary) => [escapeTeX(labels[run.id]), ...columns.map(column => {
    const number = format(column.readings[run.id]);
    return best.get(column.id)!.includes(run.id) ? `\\textbf{${number}}` : number;
  })].join(" & ") + " \\\\";
  return [comparison.comparable ? "% Matched comparison conditions" : "% Exploratory side-by-side comparison; no ranking or best-value emphasis.",
    "\\begin{table}[t]", "\\centering", "\\small", `\\begin{tabular}{l${"r".repeat(columns.length)}}`, "\\toprule",
    ["Method", ...columns.map(column => `${escapeTeX(column.metric.label.en)}${["higher", "lower"].includes(column.metric.direction) ? ` $\\${column.metric.direction === "higher" ? "uparrow" : "downarrow"}$` : ""}`)].join(" & ") + " \\\\",
    "\\midrule", ...results.map(row), "\\bottomrule", "\\end{tabular}",
    `\\caption{Recorded Know-Surgery runs. ${comparison.comparable ? "Best values under matching comparison conditions are bold." : "Exploratory side-by-side comparison; conditions differ or are incomplete."}}`,
    "\\label{tab:know-surgery-runs}", "\\end{table}"].join("\n");
}
