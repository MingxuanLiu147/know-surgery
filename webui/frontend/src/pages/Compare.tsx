import "../comparison.css";
import "../styles/comparison-plots.css";
import "../styles/run-comparison.css";
import {
  CheckSquare2,
  RefreshCw,
  Scale,
  Square,
  Search
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useSearchParams } from "react-router-dom";
import { BenchmarkComparison } from "../components/BenchmarkComparison";
import { ComparisonFairness } from "../components/ComparisonFairness";
import { benchmarks } from "../data/benchmarks";
import { quickCompareSets, runLabels, runModelName, type RunComparisonData } from "../data/run-comparison";
import { methodName } from "../components/RecipePicker";
import { formatMetric, metricDisplayLabel } from "../components/MetricsView";
import { CaseInspector } from "../components/CaseInspector";
import {
  Button,
  InlineError,
  LoadingBlock,
  OperationBadge,
  SectionHeader,
  ModalityBadge
} from "../components/ui";
import { displayTechnicalText, resultReasonText, uiErrorMessage, useI18n, type Language } from "../i18n";
import type { ResultSummary } from "../types";

function historyDescription(result: ResultSummary, language: Language): string | null {
  const history = result.metadata.history;
  if (!history || typeof history !== "object" || Array.isArray(history)) return null;
  const recorded = history as Record<string, unknown>;
  const descriptions: string[] = [];
  if (typeof recorded.step === "number") descriptions.push(language === "zh" ? `步骤 ${recorded.step}` : `Step ${recorded.step}`);
  if (recorded.reference === "pristine_model") descriptions.push(language === "zh" ? "与原始模型比较" : "Compared with the original model");
  if (recorded.evaluation_scope === "all_successful_edits_so_far") descriptions.push(language === "zh" ? "评测截至该步骤的全部成功编辑" : "Evaluates all successful edits through this step");
  return descriptions.join(" · ") || null;
}

export function Compare() {
  const { language, t } = useI18n();
  const [params, setParams] = useSearchParams();
  const showRuns = params.get("view") === "runs";
  const benchmark = benchmarks.find(item => item.id === params.get("benchmark")) || benchmarks[0];
  const chooseView = (runs: boolean) => setParams(previous => {
    const next = new URLSearchParams(previous);
    if (runs) next.set("view", "runs"); else next.delete("view");
    return next;
  }, { replace: true });
  return <div className="page performance-page">
    <header className="performance-heading"><h1>{t("compare")}</h1>
    </header>
    <div className="performance-tabs" role="group" aria-label={language === "zh" ? "结果来源" : "Result source"}>
      <button type="button" aria-pressed={!showRuns} onClick={() => chooseView(false)}>{language === "zh" ? "基准结果" : "Benchmarks"}</button>
      <button type="button" aria-pressed={showRuns} onClick={() => chooseView(true)}>{language === "zh" ? "我的运行" : "My runs"}</button>
    </div>
    {showRuns ? <RunComparison /> : <>
      <div className="benchmark-tabs" role="group" aria-label={language === "zh" ? "选择基准" : "Select benchmark"}>
        {benchmarks.map(item => <button key={item.id} type="button" aria-pressed={item.id === benchmark.id}
          onClick={() => setParams({ benchmark: item.id }, { replace: true })}>
          <span>{t(item.operation)} · {item.id === "mllmu" ? (language === "zh" ? "图文多模态" : "Image + text") : (language === "zh" ? "文本" : "Text")}</span><strong>{item.name}</strong>
        </button>)}
      </div>
      <BenchmarkComparison key={benchmark.id} benchmark={benchmark} />
    </>}
  </div>;
}

function resultLabel(result: ResultSummary): string {
  const method = result.metadata.method || result.metadata.trainer;
  const label = typeof method === "string" ? methodName(method).replace(/(?:Merge)?Editor$/, "") : "";
  const history = result.metadata.history;
  const step = history && typeof history === "object" ? (history as Record<string, unknown>).step : null;
  return label ? `${label}${typeof step === "number" ? ` · ${step}` : ""}` : displayTechnicalText(result.name);
}

function RunComparison() {
  const { language, t } = useI18n();
  const [results, setResults] = useState<ResultSummary[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<RunComparisonData | null>(null);
  const [metricId, setMetricId] = useState("");
  const [operation, setOperation] = useState("all");
  const [showAuxiliary, setShowAuxiliary] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const comparisonSurface = useRef<HTMLElement | null>(null);
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(40);
  const [loading, setLoading] = useState(true);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState("");
  const [loadAttempt, setLoadAttempt] = useState(0);
  const requestVersion = useRef(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    void api
      .results(loadAttempt > 0)
      .then((payload) => {
        if (cancelled) return;
        setResults(payload.results);
        setSelectedIds((current) => current.filter((id) => payload.results.some((result) => result.id === id)));
      })
      .catch((caught) => { if (!cancelled) setError(uiErrorMessage(caught, language)); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [loadAttempt]);

  useEffect(() => () => { requestVersion.current += 1; }, []);

  // Scroll only when a comparison request completes, not on language/view changes.
  useEffect(() => {
    if (!comparison || !window.matchMedia?.("(max-width: 1050px)").matches) return;
    const frame = window.requestAnimationFrame(() => comparisonSurface.current?.scrollIntoView?.({
      block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"
    }));
    return () => window.cancelAnimationFrame(frame);
  }, [comparison]);

  const selectResults = (ids: string[]) => {
    requestVersion.current += 1;
    setSelectedIds(ids);
    setComparison(null);
    setMetricId("");
    setComparing(false);
    setError("");
  };

  const searchIndex = useMemo(() => new Map(results.map(item =>
    [item.id, `${resultLabel(item)} ${runModelName(item)} ${item.name} ${item.path} ${JSON.stringify(item.metadata)}`.toLowerCase()]
  )), [results]);
  const normalizedQuery = query.toLowerCase();
  const visible = useMemo(
    () =>
      results.filter(
        (item) =>
          (showAuxiliary || item.quality_tier === "curated") &&
          (operation === "all" || item.operation === operation) &&
          searchIndex.get(item.id)?.includes(normalizedQuery)
      ),
    [results, operation, normalizedQuery, showAuxiliary, searchIndex]
  );

  const quickSets = useMemo(() => quickCompareSets(visible), [visible]);
  const curatedCount = results.filter(result => result.quality_tier === "curated").length;

  const runComparison = async (ids = selectedIds) => {
    if (ids.length < 2) return;
    setSelectedIds(ids);
    setComparison(null);
    setComparing(true);
    setError("");
    const version = ++requestVersion.current;
    try {
      const value = await api.compare(ids);
      if (version !== requestVersion.current) return;
      setComparison(value);
      setPickerOpen(false);
      setMetricId(value.metric_ids.find(id => value.results.some(result => result.metrics.some(metric => metric.id === id && metric.category === "efficacy"))) || value.metric_ids[0] || "");
    } catch (caught) {
      if (version === requestVersion.current) setError(uiErrorMessage(caught, language));
    } finally {
      if (version === requestVersion.current) setComparing(false);
    }
  };

  const comparisonMetrics = comparison?.results.flatMap(result => result.metrics) || [];
  const chartMetrics = comparisonMetrics.filter(metric => metric.id === metricId);
  const metricLabel = (id: string) => {
    const metric = comparisonMetrics.find(item => item.id === id);
    return metric ? metricDisplayLabel(metric, comparisonMetrics, language) : id;
  };
  const labels = runLabels(comparison?.results || []);
  const quickButtons = () => <div className="quick-compare-sets">
    {quickSets.map(set => <button type="button" key={set.id} disabled={comparing}
      onClick={() => void runComparison(set.ids)}>
      <span>{set.model} · {set.operation === "edit" || set.operation === "inject" || set.operation === "unlearning" ? t(set.operation) : set.operation}</span>
      <strong>{set.methods.join(" / ")}</strong>
    </button>)}
  </div>;

  if (loading) {
    return (
      <div className="compare-page run-comparison">
        <SectionHeader
          title={language === "zh" ? "运行对比" : "Run comparison"}
          action={
            <Button icon={Scale} disabled>
              {t("compareSelected")} · 0
            </Button>
          }
        />
        <LoadingBlock label={t("loading")} />
      </div>
    );
  }

  return (
    <div className={`compare-page run-comparison${comparison ? " has-comparison" : ""}${pickerOpen ? " is-selecting" : ""}`}>
      <SectionHeader
        title={language === "zh" ? "运行对比" : "Run comparison"}
        description={language === "zh" ? "选择已有结果，比较同一指标与逐例输出。" : "Select saved results to compare a shared metric and individual outputs."}
        action={
          <Button
            icon={Scale}
            loading={comparing}
            disabled={selectedIds.length < 2}
            onClick={() => void runComparison()}
          >
            {t("compareSelected")} · {selectedIds.length}
          </Button>
        }
      />
      {error ? <div><InlineError message={error} />
        <Button variant="secondary" icon={RefreshCw} onClick={() => {
          selectResults(selectedIds);
          setLoadAttempt((value) => value + 1);
        }}>{language === "zh" ? "重新加载结果" : "Reload results"}</Button>
      </div> : null}

      {quickSets.length > 0 && <section className="quick-compare-section" aria-label={language === "zh" ? "推荐实验组" : "Quick compare sets"}>
        <strong>{language === "zh" ? "推荐实验组" : "Quick compare sets"}</strong>
        {quickButtons()}
      </section>}
      <div className="compare-layout">
        <section className={`result-picker${comparison && !pickerOpen ? " picker-collapsed" : ""}`}>
          {comparison && <button type="button" className="mobile-picker-toggle" aria-expanded={pickerOpen}
            aria-controls="run-selection-content" onClick={() => setPickerOpen(open => !open)}>
            <strong>{language === "zh" ? `已选 ${selectedIds.length} 项` : `${selectedIds.length} selected`}</strong>
            <span>{pickerOpen ? (language === "zh" ? "收起选择" : "Close selection") : (language === "zh" ? "更改选择" : "Change selection")}</span>
          </button>}
          <div id="run-selection-content" className="run-selection-content">
          <div className="picker-toolbar">
            <strong>{language === "zh" ? `已精选 ${curatedCount} 项有效实验` : `${curatedCount} curated experiments`}</strong>
            <label className="auxiliary-toggle"><input type="checkbox" checked={showAuxiliary}
              onChange={event => { setShowAuxiliary(event.target.checked); setLimit(40); }} />
              {language === "zh" ? "显示辅助与历史记录" : "Show auxiliary and historical records"}
            </label>
            <div className="segmented-filter">
              {["all", "unlearning", "inject", "edit", "evaluation"].map(
                (value) => (
                  <button
                    key={value}
                    className={operation === value ? "active" : ""}
                    aria-pressed={operation === value}
                    onClick={() => { setOperation(value); setLimit(40); }}
                  >
                    {value === "all" ? t("all") : language === "zh" ? ({ unlearning: "遗忘", inject: "注入", edit: "编辑", evaluation: "评测" } as Record<string, string>)[value] : ({ unlearning: "Unlearning", inject: "Injection", edit: "Editing", evaluation: "Evaluation" } as Record<string, string>)[value]}
                  </button>
                )
              )}
            </div>
          </div>
          <label className="result-search"><Search size={16} /><input type="search"
            aria-label={language === "zh" ? "搜索模型、方法或运行" : "Search models, methods, or runs"}
            placeholder={language === "zh" ? "搜索模型、方法或运行" : "Search models, methods, or runs"}
            value={query} onChange={event => { setQuery(event.target.value); setLimit(40); }} /></label>
          <div className="selection-summary"><span>{language === "zh" ? `已选择 ${selectedIds.length} 项` : `${selectedIds.length} selected`}</span>
            {selectedIds.length > 0 && <button type="button" className="text-action" onClick={() => selectResults([])}>{language === "zh" ? "清空" : "Clear"}</button>}
          </div>
          <div className="result-picker-list">
            {!visible.length ? <p className="section-description">{language === "zh" ? "没有符合条件的结果。完成任务后可在这里选择对比。" : "No matching results. Complete a task to compare its results here."}</p> : null}
            {visible.slice(0, limit).map((result) => {
              const selected = selectedIds.includes(result.id);
              const history = historyDescription(result, language);
              return (
                <button
                  type="button"
                  aria-pressed={selected}
                  className={"result-pick " + (selected ? "selected" : "")}
                  data-operation={result.operation}
                  data-result-id={result.id}
                  key={result.id}
                  onClick={() => selectResults(selected
                    ? selectedIds.filter((item) => item !== result.id)
                    : selectedIds.length >= 12 ? selectedIds : [...selectedIds, result.id])}
                >
                  {selected ? (
                    <CheckSquare2 size={17} />
                  ) : (
                    <Square size={17} />
                  )}
                  <div>
                    <strong>{resultLabel(result)}</strong>
                    <span>{runModelName(result)}</span>
                    {history ? <span>{history}</span> : null}
                    <span title={result.path}>{displayTechnicalText(result.name)}</span>
                  </div>
                  <div className="run-pick-badges"><OperationBadge operation={result.operation} modality={result.modality} /><ModalityBadge modality={result.modality || "text"} /></div>
                  <div className="run-pick-metrics">{result.metrics.filter(metric => ["efficacy", "side_effect"].includes(metric.category) && typeof metric.value === "number" && Number.isFinite(metric.value)).slice(0, 2)
                    .map(metric => <span key={metric.id} title={metricDisplayLabel(metric, result.metrics, language)}>{metric.label[language]} <b>{formatMetric(metric)}</b></span>)}</div>
                </button>
              );
            })}
            {visible.length > limit && <Button variant="ghost" onClick={() => setLimit(value => value + 40)}>{language === "zh" ? `显示更多（共 ${visible.length} 项）` : `Show more (${visible.length} total)`}</Button>}
          </div>
          </div>
        </section>

        <section className="comparison-surface" ref={comparisonSurface}>
          {comparison ? (
            <>
              <ComparisonFairness comparison={comparison} />

              {comparison.metric_ids.length ? (<>
                <div className="case-metric-selector"><label className="compact-field">
                  <span>{language === "zh" ? "逐例指标" : "Per-example metric"}</span>
                  <select value={metricId} onChange={event => setMetricId(event.target.value)}>
                    {comparison.metric_ids.map(id => <option value={id} key={id}>{metricLabel(id)}</option>)}
                  </select>
                </label></div>
                {chartMetrics.length > 0 && chartMetrics.every(metric => metric.scoring === "pre_post_token_agreement") && <p className="section-description">{language === "zh"
                  ? "此指标比较更新前后的逐词预测。100% 表示预测未变，不表示参考答案正确率为 100%。"
                  : "This metric compares token predictions before and after the update. 100% means unchanged predictions, not 100% reference-answer accuracy."}</p>}
                  <details className="metric-drilldown">
                    <summary>{language === "zh" ? "所有数值与评测记录" : "All measurements and sources"}</summary>
                    {comparison.metric_ids.map(item => <section className="metric-source-row" key={item}>
                      <h4>{metricLabel(item)}</h4>
                      <dl>{comparison.results.map((result) => {
                         const metric = result.metrics.find(value => value.id === item);
                         return <div key={result.id}>
                           <dt title={result.path}>{labels[result.id]}</dt>
                           <dd>
                                  {metric && metric.value !== null && metric.value !== undefined ? formatMetric(metric) : (language === "zh" ? "不可用" : "Unavailable")}
                                  {metric?.unavailable_reason ? <p className="muted">{resultReasonText(metric.unavailable_reason, language)}</p> : null}
                                  {metric ? <details className="source-details"><summary>{language === "zh" ? "指标说明" : "Metric details"}</summary>
                                    <p>{language === "zh" ? "单位" : "Unit"}: {metric.unit || "—"}</p>
                                    <p>{language === "zh" ? "分子 / 分母" : "Numerator / denominator"}: {metric.numerator ?? "—"} / {metric.denominator ?? "—"}</p>
                                    <p>{language === "zh" ? "评分方式" : "Scoring"}: {metric.scoring || metric.measurement_kind || "—"}</p>
                                    <p>{language === "zh" ? "评测协议" : "Protocol"}: {metric.protocol_version || "—"}</p>
                                    <p>{language === "zh" ? "评测来源 / 阶段" : "Evaluator / phase"}: {metric.evaluator || "—"} / {metric.phase || "—"}</p>
                                    {metric.unavailable_reason ? <p>{language === "zh" ? "原始原因" : "Recorded reason"}: {metric.unavailable_reason}</p> : null}
                                    <p className="mono">{metric.source}</p>
                                  </details> : null}
                           </dd>
                         </div>;
                       })}</dl>
                    </section>)}
                  </details>
                </>
              ) : (
                <div className="no-common-metrics">
                  {t("noCommonMetrics")}
                </div>
              )}
              <CaseInspector key={comparison.results.map((result) => result.id).join(":") + ":" + metricId} results={comparison.results} metricId={metricId || undefined} />
            </>
          ) : (
            <div className="comparison-empty">
              <Scale size={32} />
              <strong>{t("compareSelected")}</strong>
              <span>{t("fairnessBeforeRanking")}</span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
