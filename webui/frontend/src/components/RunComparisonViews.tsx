import { ArrowDown, ArrowUp, ArrowUpDown, BarChart3, Check, Clipboard, Crosshair, Download, Table2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { bestRunIds, runComparisonCSV, runComparisonLaTeX, runLabels, runMetricColumns, runModelName, sortRunResults, type RunComparisonData, type RunMetricColumn, type RunSort } from "../data/run-comparison";
import { useI18n } from "../i18n";
import type { Metric } from "../types";
import { formatMetric, metricDisplayLabel } from "./MetricsView";
import { MetricComparisonChart } from "./MetricComparisonChart";
import { ParetoChart, type ParetoMetric } from "./ParetoChart";
import { Button } from "./ui";

const number = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const postFirst = (columns: RunMetricColumn[]) => [...columns].sort((a, b) => Number(/before|original|pre[_/]/i.test(a.metric.phase || a.metric.id)) - Number(/before|original|pre[_/]/i.test(b.metric.phase || b.metric.id)));
function matchingProtocol(column: RunMetricColumn): boolean {
  const metrics = Object.values(column.readings).filter((metric): metric is Metric => !!metric);
  return column.compatible && ["protocol_version", "measurement_kind", "scoring"].every(key => {
    const field = key as keyof Metric;
    return !!metrics[0][field] && metrics.every(metric => metric[field] === metrics[0][field]);
  });
}
export function RunComparisonViews({ comparison }: { comparison: RunComparisonData }) {
  const { language } = useI18n(), zh = language === "zh";
  const columns = useMemo(() => runMetricColumns(comparison), [comparison]);
  const shared = postFirst(columns.filter(column => column.compatible));
  const initialTarget = shared.find(column => column.metric.category === "efficacy") || shared[0];
  const initialRetention = shared.find(column => column.id !== initialTarget?.id && column.metric.category === "side_effect") || shared.find(column => column.id !== initialTarget?.id);
  const [view, setView] = useState<"chart" | "tradeoff" | "table">("chart");
  const [style, setStyle] = useState<"auto" | "bars">("auto");
  const [targetId, setTargetId] = useState(initialTarget?.id || "");
  const [retentionId, setRetentionId] = useState(initialRetention?.id || "");
  const [sort, setSort] = useState<RunSort>(null);
  const [copied, setCopied] = useState(false), [copyError, setCopyError] = useState("");
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const target = shared.find(column => column.id === targetId) || initialTarget;
  const retention = shared.find(column => column.id === retentionId) || initialRetention;
  const selectedMetrics = [target, retention].filter((column): column is RunMetricColumn => !!column);
  const metrics = comparison.results.flatMap(run => run.metrics);
  const label = (column: RunMetricColumn) => metricDisplayLabel(column.metric, metrics, language);
  const rows = sortRunResults(comparison.results, columns, sort);
  const labels = runLabels(comparison.results);
  const best = new Map(columns.map(column => [column.id, bestRunIds(comparison, column)]));
  const isBest = (id: string, column: RunMetricColumn) => best.get(column.id)!.includes(id);
  const badge = (id: string, column: RunMetricColumn) => isBest(id, column) ? <span className="best-badge">{zh ? "最优" : "Best"}</span> : null;
  const direction = (metric: Metric) => metric.direction === "higher" ? (zh ? "越高越好" : "Higher is better")
    : metric.direction === "lower" ? (zh ? "越低越好" : "Lower is better")
    : metric.direction === "closer_to_zero" ? (zh ? "越接近零越好" : "Closer to zero is better") : (zh ? "按任务解读" : "Interpret in context");
  const arrow = (metric: Metric) => metric.direction === "higher" ? "↑" : metric.direction === "lower" ? "↓" : "";
  const unitLabel = (unit: string) => ({ratio: "%", multiplier: "×", seconds: "s", milliseconds: "ms", nll: "NLL",
    value: zh ? "分值" : "Score", score: zh ? "分值" : "Score", number: zh ? "分值" : "Score", count: zh ? "数量" : "Count"
  } as Record<string, string>)[unit] || unit;
  const toggleSort = (id: string) => setSort(current => current?.id !== id ? { id, direction: "descending" }
    : current.direction === "descending" ? { id, direction: "ascending" } : null);
  const sortButton = (column: RunMetricColumn) => {
    const Icon = sort?.id !== column.id ? ArrowUpDown : sort.direction === "descending" ? ArrowDown : ArrowUp;
    return <button type="button" className="metric-sort" onClick={() => toggleSort(column.id)}
      onFocus={event => event.currentTarget.scrollIntoView?.({block: "nearest", inline: "nearest"})}
      aria-label={`${zh ? "排序" : "Sort"}: ${label(column)}`}><Icon size={14} /><span>{label(column)} {arrow(column.metric)}</span></button>;
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(runComparisonLaTeX(comparison, rows));
      setCopied(true); setCopyError(""); window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(false), 1800);
    } catch { setCopyError(zh ? "浏览器未允许复制，请允许剪贴板访问后重试。" : "Clipboard access was denied. Allow it and try again."); }
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob(["\uFEFF", runComparisonCSV(comparison, rows)], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = "know-surgery-run-comparison.csv"; anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  const percentages = selectedMetrics.filter(column => column.metric.unit === "ratio" && ["higher", "lower"].includes(column.metric.direction) &&
    Object.values(column.readings).every(metric => number(metric?.value) && metric!.value! >= 0 && metric!.value! <= 1) &&
    (comparison.comparable || matchingProtocol(column)));
  const canFacet = percentages.length > 0 && percentages.length === selectedMetrics.length;
  const facets = view === "chart" && style === "auto" && rows.length <= 3 && canFacet;
  const pair = (column: RunMetricColumn, group: "target" | "retention"): ParetoMetric => ({
    id: column.id, label: {zh: metricDisplayLabel(column.metric, metrics, "zh"), en: metricDisplayLabel(column.metric, metrics, "en")},
    direction: column.metric.direction === "lower" ? "down" : column.metric.direction === "higher" ? "up" : "context", group, unit: column.metric.unit,
    definition: {zh: "", en: ""}
  });
  const pairHasDirections = selectedMetrics.every(column => ["higher", "lower"].includes(column.metric.direction));
  const barRange = (column: RunMetricColumn) => {
    const values = rows.map(row => column.readings[row.id]?.value).filter(number);
    return [Math.min(0, ...values), column.metric.unit === "ratio" && values.every(v => v >= 0 && v <= 1) ? 1 : Math.max(0, ...values)] as const;
  };
  return <section className="run-visualization" aria-label={zh ? "运行结果图表" : "Run visualizations"}>
    <div className="benchmark-toolbar">
      <h3>{zh ? "目标效果与知识保留" : "Update effects and knowledge retention"}</h3>
      <div className="benchmark-actions">
        <div className="view-switch" role="group" aria-label={zh ? "展示方式" : "Display"}>
          <button type="button" aria-pressed={view === "chart"} onClick={() => setView("chart")}><BarChart3 size={16} />{zh ? "图表" : "Chart"}</button>
          <button type="button" aria-pressed={view === "tradeoff"} onClick={() => setView("tradeoff")}><Crosshair size={16} />{zh ? "权衡图" : "Trade-off"}</button>
          <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}><Table2 size={16} />{zh ? "数据表" : "Table"}</button>
        </div>
        <Button variant="ghost" icon={copied ? Check : Clipboard} onClick={copy}>{copied ? (zh ? "已复制" : "Copied") : "LaTeX"}</Button>
        <Button variant="ghost" icon={Download} onClick={download}>CSV</Button>
      </div>
    </div>
    {copyError && <p role="alert">{copyError}</p>}
    {view !== "table" && shared.length > 0 && <div className="benchmark-metric-controls">{selectedMetrics.map((column, index) => <div className={`metric-select metric-${index ? "retention" : "target"}`} key={index}>
      <label><span>{view === "tradeoff" ? `${index ? "X" : "Y"} ${zh ? "轴" : "axis"}` : index ? (zh ? "知识保留 / 副作用指标" : "Retention / side-effect metric") : (zh ? "目标效果指标" : "Update metric")}</span>
        <select aria-label={view === "tradeoff" ? `${index ? "X" : "Y"} ${zh ? "轴指标" : "axis metric"}` : index ? (zh ? "知识保留指标" : "Retention metric") : (zh ? "目标效果指标" : "Update metric")}
          value={column.id} onChange={event => (index ? setRetentionId : setTargetId)(event.target.value)}>
          {shared.map(option => <option key={option.id} value={option.id} disabled={option.id === (index ? target?.id : retention?.id)}>{label(option)} {arrow(option.metric)}</option>)}
        </select></label>
      <small>{direction(column.metric)} · {unitLabel(column.metric.unit)}</small>
    </div>)}</div>}
    {view === "chart" && rows.length <= 3 && canFacet && <div className="run-chart-style" role="group" aria-label={zh ? "图表布局" : "Chart layout"}>
      <button type="button" aria-pressed={style === "auto"} onClick={() => setStyle("auto")}>{zh ? "分面图" : "Facets"}</button>
      <button type="button" aria-pressed={style === "bars"} onClick={() => setStyle("bars")}>{zh ? "双列条形图" : "Paired bars"}</button>
    </div>}
    {view === "tradeoff" ? target && retention ? <>
      {!comparison.comparable && <p className="run-exploratory-note" role="note">{zh ? "当前运行条件不完全一致：仅作客观坐标分布参考，不标排名。" : "Run conditions differ or are incomplete: coordinates are shown without ranking."}</p>}
      {comparison.comparable && !pairHasDirections && <p className="run-exploratory-note">{zh ? "所选指标没有单一优劣方向，仅显示实测分布。" : "The selected metrics have no single preferred direction; only recorded values are shown."}</p>}
      <ParetoChart rows={rows.map(row => ({ method: labels[row.id], role: "updated", metrics: Object.fromEntries(selectedMetrics.map(column => [column.id, column.readings[row.id]?.value ?? null])) }))}
        xMetric={pair(retention, "retention")} yMetric={pair(target, "target")} comparable={comparison.comparable && pairHasDirections} />
    </> : <p className="section-description">{zh ? "需要两个共享数值指标才能绘制权衡图。" : "Select runs with two shared numeric metrics to draw a trade-off plot."}</p>
    : view === "chart" && facets ? <>
      <div className="run-facet-sort">{selectedMetrics.map(column => <span key={column.id}>{sortButton(column)}</span>)}</div>
      <MetricComparisonChart series={rows.map((row, index) => ({id: row.id, label: labels[row.id], shortLabel: labels[row.id].length > 12 ? String.fromCharCode(65 + index) : labels[row.id]}))}
        measures={percentages.map(column => ({id: column.id, label: label(column), direction: column.metric.direction === "lower" ? "down" : "up",
          values: rows.map(row => column.readings[row.id]?.value ?? null), bestIds: best.get(column.id)!.map(id => labels[id])}))}
        differences />
    </> : view === "chart" ? selectedMetrics.length ? <>
      <div className="benchmark-chart-scroll" role="region" aria-label={zh ? "运行对比条形图" : "Run comparison bars"} tabIndex={0}>
        <table className="benchmark-chart-table run-chart-table"><thead><tr><th scope="col">{zh ? "运行" : "Run"}</th>
          {selectedMetrics.map(column => <th scope="col" key={column.id} aria-sort={sort?.id === column.id ? sort.direction : "none"}>{sortButton(column)}</th>)}
        </tr></thead><tbody>{rows.map(row => <tr key={row.id} className="benchmark-row"><th scope="row"><strong>{labels[row.id]}</strong><small>{runModelName(row)}</small></th>
          {selectedMetrics.map((column, index) => {const metric = column.readings[row.id]; const value = metric?.value; const [lo, hi] = barRange(column);
            const width = number(value) && hi !== lo ? (value - lo) / (hi - lo) * 100 : 0;
            return <td key={column.id}><div className={`metric-bar metric-${index ? "retention" : "target"}`} data-label={label(column)}>
              <span className="metric-track" aria-hidden="true"><span style={{width: `${Math.max(0, Math.min(100, width))}%`}} /></span>
              <span className={`metric-number ${isBest(row.id, column) ? "best-value" : ""}`}>{metric && number(value) ? formatMetric(metric) : "—"}{badge(row.id, column)}</span>
            </div></td>;})}</tr>)}</tbody></table>
      </div>
      <div className="run-scale-notes">{selectedMetrics.filter(column => column.metric.unit !== "ratio").map(column => <span key={column.id}>{label(column)}: {barRange(column).map(value => Number(value.toPrecision(4))).join(" – ")} {unitLabel(column.metric.unit)}</span>)}</div>
    </> : <p className="section-description">{zh ? "所选运行没有单位一致的共享数值指标，请查看数据表与来源。" : "These runs have no shared numeric metrics with matching units. Review the table and sources."}</p>
    : <div className="table-scroll" role="region" aria-label={zh ? "全部运行指标" : "All run metrics"} tabIndex={0}>
      <table className="data-table benchmark-data-table run-data-table"><thead><tr><th scope="col">{zh ? "运行" : "Run"}</th>
        {columns.map(column => <th scope="col" key={column.id} aria-sort={sort?.id === column.id ? sort.direction : "none"}>{sortButton(column)}</th>)}
      </tr></thead><tbody>{rows.map(row => <tr key={row.id}><th scope="row"><strong>{labels[row.id]}</strong><small>{runModelName(row)}</small></th>
        {columns.map(column => {const metric = column.readings[row.id]; return <td key={column.id} data-label={label(column)}>
          <span className={isBest(row.id, column) ? "best-value" : ""}>{metric && number(metric.value) ? formatMetric(metric) : "—"}{badge(row.id, column)}</span>
        </td>;})}</tr>)}</tbody></table>
    </div>}
  </section>;
}
