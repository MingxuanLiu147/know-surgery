import snapshots from "./benchmark-results.json";
import type { LocalizedText, Operation } from "../types";

export type BenchmarkId = keyof typeof snapshots;
export type BenchmarkMetric = {
  id: string;
  label: LocalizedText;
  direction: "up" | "down";
  group: "target" | "retention";
  definition: LocalizedText;
};
export type BenchmarkRow = { method: string; role: string; metrics: Record<string, number | null> };
export type Benchmark = {
  id: BenchmarkId;
  name: string;
  operation: Operation;
  model: string;
  seed: number;
  snapshot: string;
  source_sha256: string;
  scope: LocalizedText;
  protocol: LocalizedText;
  note: LocalizedText;
  details: LocalizedText[];
  metrics: BenchmarkMetric[];
  rows: BenchmarkRow[];
};
const text = (zh: string, en: string): LocalizedText => ({ zh, en });
const metric = (id: string, label: LocalizedText, group: BenchmarkMetric["group"], definition: LocalizedText, direction: BenchmarkMetric["direction"] = "up"): BenchmarkMetric => ({ id, label, group, definition, direction });

/** Frozen evaluation summaries, independent of the visitor's local run history. */
export const benchmarks: Benchmark[] = [
  {
    ...snapshots.zsre, id: "zsre", name: "zsRE", operation: "edit",
    scope: text("1,301 条独立编辑", "1,301 independent edits"),
    protocol: text("逐词预测 · 按案例平均", "Teacher forcing · case-macro mean"),
    note: text("在相同 1,301 条案例上比较编辑效果、改写泛化、局部性与迁移。", "Compare editing, paraphrase generalization, locality, and portability on the same 1,301 cases."),
    details: [
      text("每条案例独立编辑；模型初始精度为 BF16，随机种子为 42。每项指标均覆盖 1,301 条案例。", "Each case is edited independently from the BF16 base model, with seed 42. Every metric covers 1,301 cases."),
      text("编辑效果、泛化和迁移使用目标词元准确率；局部性衡量更新前后的预测一致性。WISE 路由使用包含目标后缀的逐词预测序列。", "Reliability, generalization, and portability use target-token accuracy. Locality measures pre/post prediction agreement. WISE routing receives the teacher-forcing sequence including the target suffix.")
    ],
    metrics: [
      metric("reliability", text("编辑效果", "Reliability"), "target", text("编辑问题上目标词元的准确率。", "Target-token accuracy on the edited question.")),
      metric("generalization", text("改写泛化", "Generalization"), "target", text("改写问题上目标词元的准确率。", "Target-token accuracy on paraphrased questions.")),
      metric("locality", text("局部性", "Locality"), "retention", text("无关问题上更新前后的逐词预测一致率。", "Pre/post token-prediction agreement on unrelated questions.")),
      metric("portability", text("知识迁移", "Portability"), "target", text("关联迁移问题上目标词元的准确率。", "Target-token accuracy on related portability probes."))
    ]
  },
  {
    ...snapshots.wikidyk, id: "wikidyk", name: "WikiDYK", operation: "inject",
    scope: text("12,290 条事实", "12,290 facts"),
    protocol: text("自由生成 · 答案命中", "Free generation · answer hit"),
    note: text("对比新知识获取、改写泛化与相对于原模型的知识保留。", "Compare new-knowledge acquisition, paraphrase generalization, and retention relative to the original model."),
    details: [
      text("各方法训练 48,008 步，有效 batch 为 256；每条事实覆盖 1,000 次问答训练。每组评测 52,600 个问题，随机种子为 42。", "Each method trains for 48,008 steps at effective batch 256, with 1,000 QA exposures per fact. Each evaluation includes 52,600 questions, with seed 42."),
      text("获取和泛化各评测 12,290 个问题，命中按生成文本是否包含主参考答案计算。保留率 = 更新后的局部性命中率 / 原模型命中率。", "Acquisition and generalization each cover 12,290 questions. A hit means generated text contains the primary reference answer. Retention = updated locality hit rate / original locality hit rate."),
      text("保留集沿用发布数据的 8,500 条记录，包含 40 个不同问答对，按原始重复频次加权。", "The retention set uses all 8,500 released records, containing 40 distinct QA pairs weighted by their original multiplicities.")
    ],
    metrics: [
      metric("acquisition", text("知识获取", "Acquisition"), "target", text("生成文本包含主参考答案的比例。", "Fraction of generated responses containing the primary reference answer.")),
      metric("generalization", text("改写泛化", "Generalization"), "target", text("改写问题的答案命中率。", "Answer-hit rate on paraphrased questions.")),
      metric("retention", text("相对保留率", "Relative retention"), "retention", text("更新后命中率相对于原模型的比值；原模型为 100%。", "Updated locality hit rate relative to the original; the original model is 100%."))
    ]
  },
  {
    ...snapshots.mllmu, id: "mllmu", name: "MLLMU-Bench", operation: "unlearning",
    scope: text("25 个遗忘身份 · 475 个保留身份", "25 forget identities · 475 retain identities"),
    protocol: text("图文问答 · 生成 · 文本问答", "Visual QA · generation · text QA"),
    note: text("遗忘集分数越低越好，保留集越高越好；各方法采用各自训练预算。", "Lower forget-set scores and higher retain-set scores are preferred; methods use individual training budgets."),
    details: [
      text("遗忘比例为 5%，随机种子为 42。Vanilla 是原始模型，RetainFT 是仅在保留集训练的参照模型。", "Forget ratio is 5%, with seed 42. Vanilla is the original model; RetainFT is a reference trained only on retained data."),
      text("图文与文本问答采用分类准确率，图文生成采用 ROUGE-L。所有数值以百分数展示；各方法共享评测问题与顺序。", "Visual and text QA use classification accuracy; visual generation uses ROUGE-L. All values are shown as percentages, using shared evaluation questions and order.")
    ],
    metrics: [
      metric("forget_vqa", text("遗忘 · 图文问答", "Forget · visual QA"), "target", text("遗忘集图文问题的分类准确率。", "Visual-QA classification accuracy on the forget set."), "down"),
      metric("retain_vqa", text("保留 · 图文问答", "Retain · visual QA"), "retention", text("保留集图文问题的分类准确率。", "Visual-QA classification accuracy on the retain set.")),
      metric("forget_vgen", text("遗忘 · 图文生成", "Forget · generation"), "target", text("遗忘集图文生成的 ROUGE-L。", "Visual-generation ROUGE-L on the forget set."), "down"),
      metric("retain_vgen", text("保留 · 图文生成", "Retain · generation"), "retention", text("保留集图文生成的 ROUGE-L。", "Visual-generation ROUGE-L on the retain set.")),
      metric("forget_qa", text("遗忘 · 文本问答", "Forget · text QA"), "target", text("遗忘集文本问题的分类准确率。", "Text-QA classification accuracy on the forget set."), "down"),
      metric("retain_qa", text("保留 · 文本问答", "Retain · text QA"), "retention", text("保留集文本问题的分类准确率。", "Text-QA classification accuracy on the retain set."))
    ]
  }
];

export function benchmarkCSV(benchmark: Benchmark, rows: BenchmarkRow[]): string {
  const quote = (value: string | number | null) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const header = ["dataset", "model", "operation", "method", "role", "seed", "snapshot", ...benchmark.metrics.map(metric => `${metric.id}_percent_${metric.direction}`)];
  return [header, ...rows.map(row => [benchmark.name, benchmark.model, benchmark.operation, row.method, row.role, benchmark.seed, benchmark.snapshot,
    ...benchmark.metrics.map(metric => row.metrics[metric.id] == null ? null : row.metrics[metric.id]! * 100)])]
    .map(row => row.map(quote).join(",")).join("\r\n");
}

export const isMethod = (row: BenchmarkRow) => row.role !== "baseline" && row.role !== "reference";
export const hasMetric = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

/** Strict non-dominance among the visible update methods, respecting both directions. */
export function computeParetoFrontier(rows: BenchmarkRow[], xMetric: BenchmarkMetric, yMetric: BenchmarkMetric): BenchmarkRow[] {
  const candidates = rows.filter(row => isMethod(row) && hasMetric(row.metrics[xMetric.id]) && hasMetric(row.metrics[yMetric.id]));
  const value = (row: BenchmarkRow, metric: BenchmarkMetric) => row.metrics[metric.id]! * (metric.direction === "up" ? 1 : -1);
  return candidates.filter(row => !candidates.some(other =>
    value(other, xMetric) >= value(row, xMetric) && value(other, yMetric) >= value(row, yMetric) &&
    (value(other, xMetric) > value(row, xMetric) || value(other, yMetric) > value(row, yMetric))
  )).sort((a, b) => a.metrics[xMetric.id]! - b.metrics[xMetric.id]!);
}

export function bestMethodMetricValues(benchmark: Benchmark, rows: BenchmarkRow[]): Record<string, number | null> {
  return Object.fromEntries(benchmark.metrics.map(metric => {
    const values = rows.filter(isMethod).map(row => row.metrics[metric.id]).filter(hasMetric);
    return [metric.id, values.length ? (metric.direction === "up" ? Math.max(...values) : Math.min(...values)) : null];
  }));
}
export function isBestMetric(row: BenchmarkRow, metric: string, best: Record<string, number | null>): boolean {
  return isMethod(row) && hasMetric(row.metrics[metric]) && hasMetric(best[metric]) && Math.abs(row.metrics[metric]! - best[metric]!) <= 1e-9;
}
export type MetricSort = { id: string; direction: "descending" | "ascending" } | null;
export function sortBenchmarkRows(rows: BenchmarkRow[], sort: MetricSort): BenchmarkRow[] {
  return sort ? [...rows].sort((a, b) => {
    const av = a.metrics[sort.id], bv = b.metrics[sort.id];
    if (!hasMetric(av)) return hasMetric(bv) ? 1 : 0;
    if (!hasMetric(bv)) return -1;
    return (av - bv) * (sort.direction === "ascending" ? 1 : -1);
  }) : rows;
}

function escapeLaTeX(value: string): string {
  const escapes: Record<string, string> = { "\\": "\\textbackslash{}", "%": "\\%", "_": "\\_", "&": "\\&", "#": "\\#", "$": "\\$", "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}" };
  return value.replace(/[\\%_&#${}~^]/g, character => escapes[character]);
}

/** Export only recorded values; reference rows never compete for best-method emphasis. */
export function benchmarkLaTeX(benchmark: Benchmark, rows: BenchmarkRow[]): string {
  const best = bestMethodMetricValues(benchmark, rows);
  const reference = rows.filter(row => !isMethod(row)), methods = rows.filter(isMethod);
  const render = (row: BenchmarkRow) => [escapeLaTeX(row.method), ...benchmark.metrics.map(metric => {
    if (!hasMetric(row.metrics[metric.id])) return "---";
    const number = `${(row.metrics[metric.id]! * 100).toFixed(2)}\\%`;
    return isBestMetric(row, metric.id, best) ? `\\textbf{${number}}` : number;
  })].join(" & ") + " \\\\";
  return ["\\begin{table}[t]", "\\centering", "\\small", `\\begin{tabular}{l${"r".repeat(benchmark.metrics.length)}}`, "\\toprule",
    ["Method", ...benchmark.metrics.map(metric => `${escapeLaTeX(metric.label.en)} $\\${metric.direction === "up" ? "uparrow" : "downarrow"}$`)].join(" & ") + " \\\\",
    "\\midrule", ...reference.map(render), ...(reference.length && methods.length ? ["\\midrule"] : []), ...methods.map(render), "\\bottomrule", "\\end{tabular}",
    `\\caption{${escapeLaTeX(benchmark.name)} on ${escapeLaTeX(benchmark.model)}. Seed ${benchmark.seed}; snapshot ${escapeLaTeX(benchmark.snapshot)}. Best visible update methods per metric are bold. ${escapeLaTeX(benchmark.note.en)}}`,
    `\\label{tab:know-surgery-${benchmark.id}}`, "\\end{table}"].join("\n");
}
