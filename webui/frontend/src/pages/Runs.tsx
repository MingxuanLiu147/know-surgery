import { startVisiblePolling } from "../utils/visiblePolling";
import {
  Clock3,
  Search,
  FileOutput,
  ListFilter,
  RefreshCw,
  TerminalSquare
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { navigateTabs } from "../utils/tabs";
import { api } from "../api";
import { MetricsView, ProcessTimeline } from "../components/MetricsView";
import { RunLog } from "../components/RunLog";
import { CaseInspector } from "../components/CaseInspector";
import {
  Button,
  CopyButton,
  EmptyState,
  InlineError,
  LoadingBlock,
  OperationBadge,
  SectionHeader,
  StatusBadge
} from "../components/ui";
import { displayTechnicalText, uiErrorMessage, useI18n } from "../i18n";
import type { PlaygroundCheckpoint, ResultDetail, ResultSummary, RunRecord } from "../types";

export function Runs() {
  const { language, t } = useI18n();
  const [searchParams, setSearchParams] = useSearchParams();
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [savedResults, setSavedResults] = useState<ResultSummary[]>([]);
  const [loadingSaved, setLoadingSaved] = useState(true);
  const [savedError, setSavedError] = useState("");
  const [selected, setSelected] = useState<RunRecord | null>(null);
  const [detail, setDetail] = useState<ResultDetail | null>(null);
  const [checkpoints, setCheckpoints] = useState<PlaygroundCheckpoint[]>([]);
  const [resultState, setResultState] = useState<"loading" | "pending" | "unavailable" | "ready" | "error">("loading");
  const [resultError, setResultError] = useState("");
  const [resultAttempt, setResultAttempt] = useState(0);
  const selectedIdRef = useRef<string | undefined>(undefined);
  selectedIdRef.current = selected?.id;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("all");
  const requestedRun = useRef(searchParams.get("selected"));
  requestedRun.current = searchParams.get("selected");
  const savedResultId = searchParams.get("result");
  const [query, setQuery] = useState("");
  const tab = savedResultId || searchParams.get("view") === "saved" || (!runs.length && !searchParams.has("view") && !searchParams.has("selected")) ? "saved" : "jobs";
  const resultId = savedResultId || (tab === "jobs" ? selected?.result_id : undefined);
  const loadVersion = useRef(0);
  const savedVersion = useRef(0);
  const runsPoll = useRef<ReturnType<typeof startVisiblePolling> | null>(null);
  const languageRef = useRef(language);
  languageRef.current = language;

  const loadRuns = async () => {
    const version = ++loadVersion.current;
    try {
      const runPayload = await api.runs();
      if (version !== loadVersion.current) return;
      setRuns(runPayload.runs);
      setError("");
      const requested = requestedRun.current;
      setSelected(
        (current) =>
          runPayload.runs.find((item) => item.id === requested) ||
          runPayload.runs.find((item) => item.id === current?.id) ||
          runPayload.runs[0] ||
          null
      );
    } catch (caught) {
      if (version === loadVersion.current) setError(uiErrorMessage(caught, languageRef.current));
    } finally {
      if (version === loadVersion.current) setLoading(false);
    }
  };

  const load = () => {
    setError("");
    void runsPoll.current?.refresh();
    void loadSavedResults(true);
    setResultAttempt((value) => value + 1);
  };

  const loadSavedResults = async (refresh = false) => {
    setLoadingSaved(true);
    const version = ++savedVersion.current;
    try {
      const value = await api.results(refresh);
      if (version !== savedVersion.current) return;
      setSavedResults(value.results);
      setSavedError("");
    } catch (caught) {
      if (version === savedVersion.current) setSavedError(uiErrorMessage(caught, languageRef.current));
    } finally {
      if (version === savedVersion.current) setLoadingSaved(false);
    }
  };

  useEffect(() => {
    runsPoll.current = startVisiblePolling(async () => {
      await loadRuns();
      return 5000;
    });
    void loadSavedResults();
    return () => {
      loadVersion.current += 1;
      savedVersion.current += 1;
      runsPoll.current?.dispose();
    };
  }, []);

  useEffect(() => {
    setDetail(null);
    setResultError("");
    if (!resultId) {
      setResultState("unavailable");
      return;
    }
    let cancelled = false;
    const terminal = !!savedResultId || !!selected && ["succeeded", "failed", "stopped", "interrupted"].includes(selected.status);
    setResultState("loading");
    const pollResult = async () => {
      let again = !terminal;
      let delay = 2500;
      try {
        const value = await api.result(resultId);
        if (cancelled) return null;
        setResultError("");
        if ("kind" in value && value.kind === "pending") {
          setDetail(null);
          setResultState("pending");
          again = true;
          delay = Math.max(1000, Math.min(10000, (value.retry_after_seconds || 2) * 1000));
        } else if ("kind" in value && value.kind === "unavailable") {
          setDetail(null);
          setResultState("unavailable");
          again = false;
        } else {
          setDetail(value as ResultDetail);
          setResultState("ready");
        }
      } catch (caught) {
        if (cancelled) return null;
        setResultState("error");
        setResultError(uiErrorMessage(caught, language));
      }
      return again ? delay : null;
    };
    const poll = startVisiblePolling(pollResult);
    return () => { cancelled = true; poll.dispose(); };
  }, [selected?.id, selected?.status, resultId, resultAttempt, language]);

  const needle = query.trim().toLowerCase();
  const visibleRuns = useMemo(() => runs.filter(item =>
    (filter === "all" || item.status === filter) &&
    [item.task_name, item.id, item.operation, item.output_dir].some(value => value?.toLowerCase().includes(needle))
  ), [runs, filter, needle]);
  const activeDetail = detail?.id === resultId ? detail : null;
  useEffect(() => {
    let cancelled = false;
    void api.playgroundCheckpoints().then(value => {if (!cancelled) setCheckpoints(value.checkpoints);}).catch(() => {if (!cancelled) setCheckpoints([]);});
    return () => {cancelled = true;};
  }, []);
  const liveCheckpoint = activeDetail ? checkpoints.find(checkpoint => [checkpoint.relative_path, checkpoint.after_path].includes(activeDetail.path.replace(/\/$/, ""))) : undefined;
  const standaloneResults = savedResults.filter(result => !runs.some(run => run.result_id === result.id));

  const visibleResults = standaloneResults.filter(item => [item.name, item.operation, item.path].some(value => value?.toLowerCase().includes(needle)));
  function selectTab(next: string) {
    setQuery("");
    if (next === "saved") setSearchParams(standaloneResults.length ? {result: standaloneResults[0].id} : {view:"saved"});
    else setSearchParams(selected ? {selected:selected.id} : {view:"jobs"});
  }

  if (loading) return <LoadingBlock label={t("loading")} />;

  const locale = language === "zh" ? "zh-CN" : "en-US";
  const statusLabels: Record<string, string> = {
    queued: t("queued"),
    running: t("running"),
    stopping: t("stopping"),
    interrupted: t("interrupted"),
    succeeded: t("succeeded"),
    failed: t("failed"),
    stopped: t("stopped")
  };

  return (
    <div className="page runs-page">
      <SectionHeader
        title={t("activeRuns")}
        description={t("runsDescription")}
        action={
          <Button variant="secondary" icon={RefreshCw} onClick={load}>
            {t("refresh")}
          </Button>
        }
      />
      {error ? <InlineError message={error} /> : null}

      <div className="runs-layout">
        <section className="runs-index">
          <div className="runs-tabs" role="tablist" aria-label={t("runs")} onKeyDown={navigateTabs}>
            {(["jobs", "saved"] as const).map(view => <button key={view} type="button" role="tab"
              id={`runs-tab-${view}`} aria-controls={`runs-panel-${view}`} aria-selected={tab === view}
              tabIndex={tab === view ? 0 : -1} onClick={() => selectTab(view)}>
              {view === "jobs" ? (language === "zh" ? "工作台作业" : "Workbench jobs") : (language === "zh" ? "已保存结果" : "Saved results")}
              <span>{view === "jobs" ? runs.length : loadingSaved ? "…" : standaloneResults.length}</span>
            </button>)}
          </div>
          <label className="search-field runs-search"><Search size={15} aria-hidden="true" />
            <input type="search" aria-label={language === "zh" ? "搜索当前列表" : "Search this list"} placeholder={language === "zh" ? "按名称或路径搜索" : "Search name or path"}
              value={query} onChange={event => setQuery(event.target.value)} /></label>
          <div role="tabpanel" id="runs-panel-jobs" aria-labelledby="runs-tab-jobs" hidden={tab !== "jobs"}>
          <div className="filter-bar">
            <ListFilter size={16} />
            {["all", ...Object.keys(statusLabels)].map(
              (value) => (
                <button
                  key={value}
                  aria-pressed={filter === value}
                  className={filter === value ? "active" : ""}
                  onClick={() => setFilter(value)}
                >
                  {value === "all" ? t("all") : statusLabels[value]}
                </button>
              )
            )}
          </div>
          {visibleRuns.length ? (
            <div className="run-list">
              {visibleRuns.map((run) => (
                <button
                  className={
                    "run-list-row " +
                    (!savedResultId && selected?.id === run.id ? "selected" : "")
                  }
                  key={run.id}
                  aria-pressed={!savedResultId && selected?.id === run.id}
                  onClick={() => {
                    setSelected(run);
                    setSearchParams({ selected: run.id });
                  }}
                >
                  <div className="run-row-main">
                    <span className={"run-state state-" + run.status} />
                    <div>
                      <strong>{displayTechnicalText(run.task_name)}</strong>
                      <small>{statusLabels[run.status] || run.status}</small>
                    </div>
                  </div>
                  <div className="run-row-meta">
                    <OperationBadge operation={run.operation} />
                    <span>
                      <Clock3 size={13} />
                      {new Date(run.created_at).toLocaleString(locale)}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          ) : (
            <EmptyState icon={TerminalSquare} title={t("noRuns")} />
          )}
          </div>
          <div className="saved-results-index" role="tabpanel" id="runs-panel-saved" aria-labelledby="runs-tab-saved" hidden={tab !== "saved"}>
            {loadingSaved && !savedResults.length && <p role="status" className="muted">{t("loading")}</p>}
            {!loadingSaved && !visibleResults.length && !savedError && <p className="muted">{language === "zh" ? "没有匹配的结果。" : "No matching results."}</p>}
            {savedError && <InlineError message={savedError} />}
            <div className="run-list">
              {visibleResults.map(result => <button key={result.id}
                className={"run-list-row " + (savedResultId === result.id ? "selected" : "")}
                aria-pressed={savedResultId === result.id} onClick={() => setSearchParams({ result: result.id })}>
                <strong>{displayTechnicalText(result.name)}</strong>
                <div className="run-row-meta"><OperationBadge operation={result.operation} /><StatusBadge level={result.evidence_level} compact /></div>
              </button>)}
            </div>
          </div>
        </section>

        <div className="run-detail">
          {tab === "jobs" && <RunLog
            run={selected}
            onChange={(value) => {
              if (selectedIdRef.current !== value.id) return;
              setSelected(value);
              setRuns((current) =>
                current.map((item) =>
                  item.id === value.id ? value : item
                )
              );
            }}
          />}
          {selected && tab === "jobs" ? (
            <section className="run-metadata">
              <div className="subsection-title">
                <h3>{t("auditTrace")}</h3>
                <StatusBadge level={selected.evidence_level} compact />
              </div>
              <dl className="metadata-grid">
                <div>
                  <dt>{t("output")}</dt>
                  <dd className="output-path">
                    <span className="mono" title={selected.output_dir}>{displayTechnicalText(selected.output_dir)}</span><CopyButton text={selected.output_dir} />
                  </dd>
                </div>
                <div>
                  <dt>{t("exitCode")}</dt>
                  <dd>{selected.exit_code ?? t("pending")}</dd>
                </div>
                <div>
                  <dt>{t("started")}</dt>
                  <dd>
                    {selected.started_at
                      ? new Date(selected.started_at).toLocaleString(locale)
                      : t("pending")}
                  </dd>
                </div>
                <div>
                  <dt>{t("finished")}</dt>
                  <dd>
                    {selected.finished_at
                      ? new Date(selected.finished_at).toLocaleString(locale)
                      : t("pending")}
                  </dd>
                </div>
              </dl>
            </section>
          ) : null}
          {resultId && !activeDetail ? <section className="run-result" aria-live="polite">
            <h3>{t("results")}</h3>
            {resultState === "loading" ? <LoadingBlock label={language === "zh" ? "正在读取结果" : "Loading results"} />
              : resultState === "pending" ? <p className="section-description">{language === "zh" ? "任务已启动，结果生成后会自动显示。" : "The task has started. Results will appear when available."}</p>
              : resultState === "error" ? <InlineError message={resultError} />
              : <p className="section-description">{language === "zh" ? "此运行没有可读取的结果，请查看日志了解运行情况。" : "No readable results are available for this run. Check its logs for details."}</p>}
            {["error", "unavailable"].includes(resultState) ? <Button variant="secondary" icon={RefreshCw} onClick={() => setResultAttempt((value) => value + 1)}>{language === "zh" ? "重新读取结果" : "Retry results"}</Button> : null}
          </section> : null}
          {activeDetail ? (
            <section className="run-result">
              <div className="subsection-title">
                <h3>{savedResultId ? (language === "zh" ? "已保存的实验结果 · 只读" : "Saved experiment result · Read only") : t("results")}</h3>
                {liveCheckpoint && <Link className="button button-secondary" to={"/playground?checkpoint=" + liveCheckpoint.id}>{language === "zh" ? "实时对比前后模型" : "Live Before vs. After"} →</Link>}
                <a
                  className="button button-secondary"
                  href={"/api/v1/results/" + activeDetail.id + "/report"}
                >
                  <FileOutput size={16} />
                  {t("downloadReport")}
                </a>
              </div>
              {savedResultId && <p className="section-description">{displayTechnicalText(activeDetail.name)}</p>}
              <MetricsView metrics={activeDetail.metrics.filter(metric => metric.category !== "diagnostic" || metric.value !== null)} />
              <ProcessTimeline result={activeDetail} />
              <CaseInspector key={activeDetail.id} results={[activeDetail]} />
            </section>
          ) : null}
        </div>
      </div>
    </div>
  );
}
