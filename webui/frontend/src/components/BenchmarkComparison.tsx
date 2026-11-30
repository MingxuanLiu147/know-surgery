import { ArrowDown, ArrowUp, BarChart3, Download, Table2 } from "lucide-react";
import { useState } from "react";
import { benchmarkCSV, type Benchmark, type BenchmarkMetric, type BenchmarkRow } from "../data/benchmarks";
import { useI18n } from "../i18n";
import { Button } from "./ui";

function Direction({ metric }: { metric: BenchmarkMetric }) {
  const Icon = metric.direction === "up" ? ArrowUp : ArrowDown;
  return <Icon size={14} aria-hidden="true" />;
}

export function BenchmarkComparison({ benchmark }: { benchmark: Benchmark }) {
  const { language } = useI18n();
  const [view, setView] = useState<"chart" | "table">("chart");
  const [hidden, setHidden] = useState<string[]>([]);
  const [target, setTarget] = useState(benchmark.metrics.find(metric => metric.group === "target")!.id);
  const [retention, setRetention] = useState(benchmark.metrics.find(metric => metric.group === "retention")!.id);
  const visible = benchmark.rows.filter(row => !hidden.includes(row.method));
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
            <button type="button" aria-pressed={view === "table"} onClick={() => setView("table")}><Table2 size={16} />{language === "zh" ? "数据表" : "Table"}</button>
          </div>
          <Button variant="ghost" icon={Download} onClick={exportData}>CSV</Button>
        </div>
      </div>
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
      {view === "chart" ? <>
        <div className="benchmark-chart-scroll" role="region" aria-label={language === "zh" ? "方法对比图" : "Method comparison chart"} tabIndex={0}>
          <table className="benchmark-chart-table">
            <thead><tr>
              <th scope="col">{language === "zh" ? "方法" : "Method"}</th>
              {selectedMetrics.map((metric, index) => <th scope="col" key={metric.group}>
                <label className={`metric-select metric-${metric.group}`}>
                  <span>{metric.group === "target" ? (language === "zh" ? "目标效果" : "Update effect") : (language === "zh" ? "知识保留" : "Knowledge retention")}</span>
                  <select aria-label={metric.group === "target" ? (language === "zh" ? "目标效果指标" : "Update metric") : (language === "zh" ? "知识保留指标" : "Retention metric")}
                    value={metric.id} onChange={event => (index === 0 ? setTarget : setRetention)(event.target.value)}>
                    {benchmark.metrics.filter(option => option.group === metric.group).map(option => <option key={option.id} value={option.id}>
                      {option.label[language]} {option.direction === "up" ? "↑" : "↓"}
                    </option>)}
                  </select>
                  <small>{metric.direction === "up" ? (language === "zh" ? "越高越好" : "Higher is better") : (language === "zh" ? "越低越好" : "Lower is better")}</small>
                </label>
              </th>)}
            </tr></thead>
            <tbody>{visible.map(row => <tr key={row.method} className={`benchmark-row role-${row.role}`}>
              <th scope="row">{rowHeading(row)}</th>
              {selectedMetrics.map(metric => <td key={metric.id}>
                <div className={`metric-bar metric-${metric.group}`} data-label={metric.label[language]}>
                  <span className="metric-track" aria-hidden="true"><span style={{ width: `${Math.max(0, Math.min(100, (row.metrics[metric.id] ?? 0) * 100))}%` }} /></span>
                  <span className="metric-number">{percent(row.metrics[metric.id])}</span>
                </div>
              </td>)}
            </tr>)}</tbody>
          </table>
        </div>
        <div className="benchmark-definitions">{selectedMetrics.map(metric => <p key={metric.id}><strong>{metric.label[language]}</strong>{metric.definition[language]}</p>)}</div>
      </> : <div className="table-scroll" role="region" aria-label={language === "zh" ? "全部评测指标" : "All evaluation metrics"} tabIndex={0}>
        <table className="data-table benchmark-data-table">
          <thead><tr><th scope="col">{language === "zh" ? "方法" : "Method"}</th>{benchmark.metrics.map(metric => <th scope="col" key={metric.id} title={metric.definition[language]}>
            <span>{metric.label[language]} <Direction metric={metric} /></span>
          </th>)}</tr></thead>
          <tbody>{visible.map(row => <tr key={row.method} className={`role-${row.role}`}>
            <th scope="row">{rowHeading(row)}</th>
            {benchmark.metrics.map(metric => <td key={metric.id}>{percent(row.metrics[metric.id])}</td>)}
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
