import { ArrowDown, ArrowUp, ArrowUpDown, BarChart3, Check, Clipboard, Crosshair, Download, Table2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { benchmarkCSV, benchmarkLaTeX, bestMethodMetricValues, isBestMetric, sortBenchmarkRows, type MetricSort, type Benchmark, type BenchmarkMetric, type BenchmarkRow } from "../data/benchmarks";
import { useI18n } from "../i18n";
import { MetricComparisonChart } from "./MetricComparisonChart";
import { Button } from "./ui";
import { ParetoChart } from "./ParetoChart";

function Direction({ metric }: { metric: BenchmarkMetric }) {
  const Icon = metric.direction === "up" ? ArrowUp : ArrowDown;
  return <Icon size={14} aria-hidden="true" />;
}

export function BenchmarkComparison({ benchmark }: { benchmark: Benchmark }) {
  const { language } = useI18n();
  const [view, setView] = useState<"chart" | "tradeoff" | "table">("chart");
  const [hidden, setHidden] = useState<string[]>(() => benchmark.id === "zsre"
    ? benchmark.rows.filter(row => !["FT", "IKE"].includes(row.method)).map(row => row.method)
    : []);
  const [target, setTarget] = useState(benchmark.metrics.find(metric => metric.group === "target")!.id);
  const [retention, setRetention] = useState(benchmark.metrics.find(metric => metric.group === "retention")!.id);
  const [sort, setSort] = useState<MetricSort>(null);
  const [copied, setCopied] = useState(false), [copyError, setCopyError] = useState("");
  const copyTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(copyTimer.current), []);
  const visible = sortBenchmarkRows(benchmark.rows.filter(row => !hidden.includes(row.method)), sort);
  const best = bestMethodMetricValues(benchmark, visible);
  const toggleSort = (id: string) => setSort(current => current?.id !== id ? { id, direction: "descending" }
    : current.direction === "descending" ? { id, direction: "ascending" } : null);
  const sortButton = (metric: BenchmarkMetric) => {
    const Icon = sort?.id !== metric.id ? ArrowUpDown : sort.direction === "descending" ? ArrowDown : ArrowUp;
    return <button type="button" className="metric-sort" onClick={() => toggleSort(metric.id)}
      onFocus={event => event.currentTarget.scrollIntoView({block: "nearest", inline: "nearest"})}
      aria-label={`${language === "zh" ? "排序" : "Sort"}: ${metric.label[language]}`}
      title={sort?.id === metric.id ? (sort.direction === "descending" ? (language === "zh" ? "降序" : "Descending") : (language === "zh" ? "升序" : "Ascending")) : (language === "zh" ? "默认顺序" : "Default order")}>
      <Icon size={14} /><span>{metric.label[language]}</span>
    </button>;
  };
  const badge = (row: BenchmarkRow, metric: BenchmarkMetric) => isBestMetric(row, metric.id, best)
    ? <span className="best-badge">{language === "zh" ? "最优" : "Best"}</span> : null;
  const copyLaTeX = async () => {
    try {
      await navigator.clipboard.writeText(benchmarkLaTeX(benchmark, visible));
      setCopied(true); setCopyError(""); window.clearTimeout(copyTimer.current);
      copyTimer.current = window.setTimeout(() => setCopied(false), 1800);
    } catch { setCopyError(language === "zh" ? "浏览器未允许复制，请允许剪贴板访问后重试。" : "Clipboard access was denied. Allow it and try again."); }
  };
  const selectedMetrics = [target, retention].map(id => benchmark.metrics.find(metric => metric.id === id)!);
  const percent = (value: number | null | undefined) => value == null ? "—" : `${(value * 100).toFixed(2)}%`;
  const roleLabel = (role: string) => role === "baseline" ? (language === "zh" ? "原始模型" : "Original")
    : role === "reference" ? (language === "zh" ? "保留集参照" : "Retain reference") : "";
  const rowHeading = (row: BenchmarkRow) => <><strong>{row.method}</strong>{roleLabel(row.role) && <small>{roleLabel(row.role)}</small>}</>;
  const exportData = () => {
    const url = URL.createObjectURL(new Blob(["\uFEFF", benchmarkCSV(benchmark, visible)], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url; link.download = `know-surgery-${benchmark.id}-${benchmark.snapshot}.csv`;
    link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  return <section className="benchmark-content" aria-label={benchmark.name}>
    <div className="benchmark-context">
      <div className="benchmark-context-title"><h2>{benchmark.name}</h2><span>{benchmark.scope[language]}</span></div>
      <p>{benchmark.note[language]}</p>
      <dl className="benchmark-facts">
        <div><dt>{language === "zh" ? "模型" : "Model"}</dt><dd>{benchmark.model}</dd></div>
        <div><dt>{language === "zh" ? "评测方式" : "Evaluation"}</dt><dd>{benchmark.protocol[language]}</dd></div>
        <div><dt>{language === "zh" ? "结果日期" : "Results as of"}</dt><dd>{benchmark.snapshot}</dd></div>
      </dl>
    </div>

    <section className="benchmark-results">
      <div className="benchmark-toolbar">
        <h3>{language === "zh" ? "目标效果与知识保留" : "Update effects and knowledge retention"}</h3>
        <div className="benchmark-actions">
          <div className="view-switch" role="group" aria-label={language === "zh" ? "展示方式" : "Display"}>
            <button type="button" aria-pressed={view === "chart"} onClick={() => setView("chart")}><BarChart3 size={16} />{language === "zh" ? "图表" : "Chart"}</button>
            <button type="button" aria-pressed={view === "tradeoff"} onClick={() => setView("tradeoff")}><Crosshair size={16} />{language === "zh" ? "权衡图" : "Trade-off"}</button>
            <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}><Table2 size={16} />{language === "zh" ? "数据表" : "Table"}</button>
          </div>
          <Button variant="ghost" icon={copied ? Check : Clipboard} onClick={copyLaTeX}>{copied ? (language === "zh" ? "已复制" : "Copied") : "LaTeX"}</Button>
          <Button variant="ghost" icon={Download} onClick={exportData}>CSV</Button>
        </div>
      </div>
      {copyError && <p role="alert">{copyError}</p>}
      <details className="method-filter">
        <summary>{language === "zh" ? "选择方法" : "Select methods"} <span>{visible.length} / {benchmark.rows.length}</span></summary>
        <div className="method-choices">
          {benchmark.rows.map(row => <label key={row.method}>
            <input type="checkbox" checked={!hidden.includes(row.method)}
              disabled={visible.length === 1 && !hidden.includes(row.method)}
              onChange={event => setHidden(current => event.target.checked ? current.filter(method => method !== row.method) : [...current, row.method])} />
            {row.method}
          </label>)}
          <button type="button" className="text-action" onClick={() => setHidden([])}>{language === "zh" ? "全选" : "Select all"}</button>
        </div>
      </details>
      {view !== "table" && <div className="benchmark-metric-controls">{selectedMetrics.map((metric, index) => <div className={`metric-select metric-${metric.group}`} key={metric.group}>
        <label><span>{metric.group === "target" ? (language === "zh" ? "目标效果指标" : "Update metric") : (language === "zh" ? "知识保留指标" : "Retention metric")}</span>
        <select value={metric.id} onChange={event => (index === 0 ? setTarget : setRetention)(event.target.value)}>
          {benchmark.metrics.filter(option => option.group === metric.group).map(option => <option key={option.id} value={option.id}>{option.label[language]} {option.direction === "up" ? "↑" : "↓"}</option>)}
        </select></label>
        {view === "chart" && visible.length <= 3 && sortButton(metric)}
      </div>)}</div>}
      {view === "tradeoff" ? <ParetoChart rows={visible} xMetric={selectedMetrics[1]} yMetric={selectedMetrics[0]} /> :
      view === "chart" && visible.length <= 3 ? <MetricComparisonChart
        series={visible.map(row => ({ id: row.method, label: row.method, shortLabel: row.method }))}
        measures={benchmark.metrics.map(metric => ({
          id: metric.id, label: metric.label[language], description: metric.definition[language], direction: metric.direction,
          values: visible.map(row => row.metrics[metric.id] ?? null),
          bestIds: visible.filter(row => isBestMetric(row, metric.id, best)).map(row => row.method)
        }))}
        differences
      /> : view === "chart" ? <>
        <div className="benchmark-chart-scroll" role="region" aria-label={language === "zh" ? "方法对比图" : "Method comparison chart"} tabIndex={0}>
          <table className="benchmark-chart-table">
            <thead><tr>
              <th scope="col">{language === "zh" ? "方法" : "Method"}</th>
              {selectedMetrics.map(metric => <th scope="col" key={metric.id} aria-sort={sort?.id === metric.id ? sort.direction : "none"}>
                {sortButton(metric)}<small className="metric-direction">{metric.direction === "up" ? (language === "zh" ? "越高越好" : "Higher is better") : (language === "zh" ? "越低越好" : "Lower is better")}</small>
              </th>)}
            </tr></thead>
            <tbody>{visible.map(row => <tr key={row.method} className={`benchmark-row role-${row.role}`}>
              <th scope="row">{rowHeading(row)}</th>
              {selectedMetrics.map(metric => <td key={metric.id}>
                <div className={`metric-bar metric-${metric.group}`} data-label={metric.label[language]}>
                  <span className="metric-track" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(100, (row.metrics[metric.id] ?? 0) * 100))}%` }} /></span>
                  <span className={"metric-number " + (isBestMetric(row, metric.id, best) ? "best-value" : "")}>{percent(row.metrics[metric.id])}{badge(row, metric)}</span>
                </div>
              </td>)}
            </tr>)}</tbody>
          </table>
        </div>
        <div className="benchmark-definitions">{selectedMetrics.map(metric => <p key={metric.id}><strong>{metric.label[language]}</strong>{metric.definition[language]}</p>)}</div>
      </> : <div className="table-scroll" role="region" aria-label={language === "zh" ? "全部评测指标" : "All evaluation metrics"} tabIndex={0}>
        <table className="data-table benchmark-data-table">
          <thead><tr><th scope="col">{language === "zh" ? "方法" : "Method"}</th>{benchmark.metrics.map(metric => <th scope="col" key={metric.id} title={metric.definition[language]} aria-sort={sort?.id === metric.id ? sort.direction : "none"}>
            {sortButton(metric)} <Direction metric={metric} />
          </th>)}</tr></thead>
          <tbody>{visible.map(row => <tr key={row.method} className={`role-${row.role}`}>
            <th scope="row">{rowHeading(row)}</th>
            {benchmark.metrics.map(metric => <td key={metric.id} data-label={metric.label[language]}><span className={isBestMetric(row, metric.id, best) ? "best-value" : ""}>{percent(row.metrics[metric.id])}{badge(row, metric)}</span></td>)}
          </tr>)}</tbody>
        </table>
      </div>}
      <div className="benchmark-footer"><span>{language === "zh" ? "随机种子" : "Seed"} {benchmark.seed}</span>
        <details className="benchmark-protocol"><summary>{language === "zh" ? "评测设置与指标定义" : "Evaluation settings and definitions"}</summary>
          <div>{benchmark.details.map((detail, index) => <p key={index}>{detail[language]}</p>)}
            {benchmark.metrics.map(metric => <p key={metric.id}><strong>{metric.label[language]}：</strong>{metric.definition[language]} {metric.direction === "up" ? (language === "zh" ? "越高越好。" : "Higher is better.") : (language === "zh" ? "越低越好。" : "Lower is better.")}</p>)}
          </div>
        </details>
      </div>
    </section>
  </section>;
}
