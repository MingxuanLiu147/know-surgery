import { CheckCircle2, ChevronRight, FlaskConical } from "lucide-react";
import { Link } from "react-router-dom";
import { methodName, datasetName } from "../../components/RecipePicker";
import { formatMetric, metricDisplayLabel } from "../../components/MetricsView";
import { OperationBadge, StatusBadge } from "../../components/ui";
import { starters } from "./presets";
import type { WorkbenchView } from "./useWorkbench";

export function TaskRail(view: WorkbenchView) {
  const {
    language, t, operation, modality, recipeId, experiment, model, trainer, datasets, seed, smoke,
    baseSelections, overrides, currentRun, selectedRecipe, relatedDemos, composeResult,
    reviewConfirmed, runStatusLabels
  } = view;
  const datasetLabel = baseSelections.datasets
    ? Object.values(baseSelections.datasets).join(", ")
    : experiment
      ? composeResult?.preflight?.datasets.map(item => item.key).join(", ")
      : datasetName(selectedRecipe?.datasets || datasets);
  return (
    <aside className="workbench-rail">
      <section className="rail-section task-summary" aria-live="polite">
        <h2>{language === "zh" ? "当前任务" : "Current task"}</h2>
        <OperationBadge operation={operation} modality={modality} />
        <dl>
          <div><dt>{t("modality")}</dt><dd>{modality === "text" ? (language === "zh" ? "文本" : "Text") : (language === "zh" ? "图文" : "Image + text")}</dd></div>
          {(selectedRecipe?.experiment || experiment) && <div><dt>{t("recipe")}</dt><dd>{selectedRecipe?.experiment || experiment}</dd></div>}
          <div><dt>{t("dataset")}</dt><dd>{datasetLabel || "—"}</dd></div>
          {(!experiment || baseSelections.model) && <>
            <div><dt>{t("model")}</dt><dd>{baseSelections.model || selectedRecipe?.model || model}</dd></div>
            <div><dt>{t("method")}</dt><dd>{methodName(baseSelections.trainer || selectedRecipe?.trainer || trainer)}</dd></div>
          </>}
          <div><dt>{t("seed")}</dt><dd>{seed}</dd></div>
          <div><dt>{language === "zh" ? "执行范围" : "Run scope"}</dt><dd>{smoke
            ? t(operation === "edit" ? "limitEdits" : "limitSteps")
            : composeResult?.preflight?.datasets.length
              ? composeResult.preflight.datasets.map(item => `${item.count} ${language === "zh" ? "条" : "records"}`).join(" + ")
              : recipeId === starters[operation].recipe && !Object.keys(overrides).length && !Object.values(baseSelections).some(Boolean)
                ? (operation === "unlearning" ? (language === "zh" ? "50 条遗忘 + 50 条保留" : "50 forget + 50 retain records") : `${starters[operation].cases} ${language === "zh" ? "条知识" : "knowledge records"}`)
                : (language === "zh" ? "预览后显示样本范围" : "Preview to resolve the data scope")}</dd></div>
        </dl>
        <ol className="task-progress">
          <li className="is-complete"><span className="step-marker"><CheckCircle2 size={16} /></span>{language === "zh" ? "设置任务" : "Configure task"}</li>
          <li className={reviewConfirmed ? "is-complete" : "is-current"}><span className="step-marker">{reviewConfirmed ? <CheckCircle2 size={16} /> : "2"}</span>{t("preview")}</li>
          <li className={currentRun?.status === "succeeded" ? "is-complete" : currentRun || reviewConfirmed ? "is-current" : "is-pending"}><span className="step-marker">{currentRun?.status === "succeeded" ? <CheckCircle2 size={16} /> : "3"}</span><span>{t("runNow")}{currentRun && <small>{runStatusLabels[currentRun.status] || currentRun.status}</small>}</span></li>
          <li className={currentRun?.status === "succeeded" ? "is-complete" : "is-pending"}><span className="step-marker">{currentRun?.status === "succeeded" ? <CheckCircle2 size={16} /> : "4"}</span>{currentRun?.status === "succeeded"
            ? <Link to={"/runs?selected=" + currentRun.id}>{t("reviewEffects")} →</Link> : t("reviewEffects")}</li>
        </ol>
        {currentRun && <Link to={"/runs?selected=" + currentRun.id}>{t("runs")} <ChevronRight size={14} /></Link>}
        <Link className="summary-comparison-link" to={"/compare?benchmark=" + (operation === "edit" ? "zsre" : operation === "inject" ? "wikidyk" : "mllmu")}>
          {language === "zh" ? "查看方法性能对比" : "Compare method performance"} <ChevronRight size={15} />
        </Link>
      </section>

      {relatedDemos.length > 0 && <section className="rail-section demo-section">
        <div className="rail-title">
          <FlaskConical size={17} />
          <h2>{t("verifiedSnapshot")}</h2>
        </div>
        <div className="demo-list">
          {relatedDemos.map((demo) => (
            <article className="demo-card" key={demo.slug}>
              <div className="demo-card-head">
                <OperationBadge operation={demo.result.operation} modality={demo.result.modality || "text"} />
                <StatusBadge
                  level={demo.result.evidence_level}
                  compact
                />
              </div>
              <strong>{demo.title[language]}</strong>
              <p>{demo.summary[language]}</p>
              <div className="metrics-view compact"><div className="metric-grid">
                {["reliability", "generalization", "locality", "portability"].flatMap(name =>
                  demo.result.metrics.filter(metric => metric.metric_name === name && metric.value != null)
                ).map(metric => <article className="metric-card" key={metric.id}>
                  <div className="metric-card-top"><span>{metricDisplayLabel(metric, demo.result.metrics, language)}</span></div>
                  <strong>{formatMetric(metric)}</strong>
                </article>)}
              </div></div>
              {demo.result.metrics.some(metric => metric.value != null && metric.scoring === "pre_post_token_agreement") &&
                <details className="source-details"><summary>{language === "zh" ? "局部性指标说明" : "About locality"}</summary>
                  <p>{language === "zh" ? "衡量更新前后预测是否一致；保持不变不等于回答正确。"
                    : "Measures whether predictions stay unchanged, not whether the answers are correct."}</p>
                </details>}
              <Link className="button button-secondary" to={"/runs?result=" + demo.result.id}>
                {language === "zh" ? "打开已保存的结果" : "Open saved result"} <ChevronRight size={14} />
              </Link>
            </article>
          ))}
        </div>
      </section>}
    </aside>
  );
}
