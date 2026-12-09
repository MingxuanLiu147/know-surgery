import { ArrowRight, Bot, Code2, FileCode2, GitBranch, MessageSquareText, Play, RefreshCw } from "lucide-react";
import { DataUpload } from "../components/DataUpload";
import { TextDiff } from "../components/TextDiff";
import { navigateTabs } from "../utils/tabs";
import { Button, InlineError, LoadingBlock, ModalityBadge, modalityOperationLabel, OperationBadge, SectionHeader, StatusBadge } from "../components/ui";
import { displayTechnicalText } from "../i18n";
import { operationIcons, operationHelp, operationMetricKeys } from "./workbench/presets";
import { RecipeSection } from "./workbench/RecipeSection";
import { AgentSection } from "./workbench/AgentSection";
import { TaskRail } from "./workbench/TaskRail";
import { useWorkbench } from "./workbench/useWorkbench";

export function Workbench() {
  const workbench = useWorkbench();
  const {
    catalog, loading, setLoadAttempt, error, unavailable, language, t,
    operation, setOperation, modality, setModality, plan, setPlan, seed, overridesDraft,
    agentTrace, workbenchMode, setWorkbenchMode, showUpload, setShowUpload, uploadSectionRef,
    responseExample, applyConfiguration, planning, composing, running, compose, run,
    readiness, runDisabled
  } = workbench;
  if (loading) return <LoadingBlock label={t("loading")} />;
  if (!catalog) {
    return (
      <div className="page workbench-page">
        {error ? <InlineError message={error} /> : null}
        <Button
          variant="secondary"
          icon={RefreshCw}
          onClick={() => setLoadAttempt((attempt) => attempt + 1)}
        >
          {t("refresh")}
        </Button>
      </div>
    );
  }

  const view = { ...workbench, catalog };
  return (
    <div className="page workbench-page">
      <section className="workbench-heading">
        <div>
          <h1>{t("workbench")}</h1>
          <p>{operationHelp[language][operation]}</p>
        </div>
      </section>

      {error ? <InlineError message={error} /> : null}
      {unavailable.length > 0 && <p role="status">{language === "zh" ? "部分辅助资料未能加载" : "Some supporting resources could not be loaded"} · {unavailable.map(key => ({ demos: (language === "zh" ? "演示" : "Demos"), skills: t("skills"), responseExamples: t("beforeAfterResponse") }[key])).join(", ")}</p>}

      <div className="workbench-modality filter-segments" role="group" aria-label={t("modality")}>
        {(["text", "multimodal"] as const).map(value => <button type="button" key={value}
          aria-pressed={modality === value}
          onClick={() => { setModality(value); setPlan(null); }}>
          <ModalityBadge modality={value} />
        </button>)}
      </div>

      <div
        className="operation-segments"
        role="tablist"
        aria-label={t("operation")}
        onKeyDown={navigateTabs}
      >
        {catalog.operations.map((item) => {
          const Icon = operationIcons[item.id];
          return (
            <button
              type="button"
              role="tab"
              id={`operation-${item.id}`}
              aria-controls="operation-panel"
              tabIndex={operation === item.id ? 0 : -1}
              aria-selected={operation === item.id}
              className={"operation-segment segment-" + item.id}
              key={item.id}
              onClick={() => {
                setOperation(item.id);
              }}
            >
              <Icon size={18} />
              <span>{modality === "multimodal" ? modalityOperationLabel(item.id, modality, language) : item.label[language]}</span>
              <small>{t(operationMetricKeys[item.id])}</small>
            </button>
          );
        })}
      </div>

      <div className="workbench-modes" role="tablist" aria-label={t("workbenchMode")} onKeyDown={navigateTabs}>
        {(["config", "agent"] as const).map(mode => <button type="button" role="tab" key={mode}
          id={`mode-${mode}`} aria-controls={`panel-${mode}`} aria-selected={workbenchMode === mode}
          tabIndex={workbenchMode === mode ? 0 : -1} onClick={() => setWorkbenchMode(mode)}>
          {mode === "config" ? <Code2 size={16} /> : <Bot size={16} />}
          {t(mode === "config" ? "recipeConfig" : "agentPlanner")}
          {mode === "agent" && (plan || agentTrace) && <span className="mode-status">{agentTrace && ["pending", "running", "cancelling"].includes(agentTrace.status) ? t("running") : t("planAvailable")}</span>}
        </button>)}
      </div>

      <div id="operation-panel" role="tabpanel" aria-labelledby={`operation-${operation}`}>

      {responseExample ? (
        <details className="reference-example" open>
          <summary>{t("beforeAfterResponse")} · {responseExample.model} · {responseExample.method}</summary>
        <section className={"response-comparison response-" + operation}>
          <div className="response-comparison-head">
            <div>
              <h2>{t("beforeAfterResponse")}</h2>
            </div>
            <div className="response-example-meta">
              <OperationBadge operation={operation} modality={modality} />
              <span>{responseExample.model}</span>
              <span>{responseExample.method}</span>
              <StatusBadge level={responseExample.evidence_level} compact />
            </div>
          </div>
          <div className="response-prompt">
            <MessageSquareText size={17} />
            <div>
              <span>{t("probeQuestion")}</span>
              <strong>{responseExample.prompt}</strong>
              <small>
                {t("expectedAnswer")}: {responseExample.expected}
              </small>
            </div>
          </div>
          <div className="response-pair">
            <article>
              <span>{t("beforeUpdate")}</span>
              <p><TextDiff before={responseExample.before_response} after={responseExample.after_response} side="before" /></p>
            </article>
            <ArrowRight size={18} aria-hidden="true" />
            <article className="response-after">
              <span>{t("afterUpdate")}</span>
              <p><TextDiff before={responseExample.before_response} after={responseExample.after_response} side="after" /></p>
            </article>
          </div>
          <div className="response-comparison-foot">
            <p>{responseExample.outcome[language]}</p>
            <span
              title={displayTechnicalText(
                responseExample.source_artifacts.join("\n")
              )}
            >
              {responseExample.sources_available
                ? t("auditedArtifacts")
                : t("missingArtifacts")}
              {" · "}
              {displayTechnicalText(responseExample.dataset)}
            </span>
          </div>
        </section>
        </details>
      ) : null}

      <div className="workbench-grid">
        <div className="workbench-main">
          <RecipeSection {...view} />
          <AgentSection {...view} />

          {(modality === "text" || operation === "inject") ? (
            <section
              className="panel custom-data-panel"
              hidden={workbenchMode !== "config"}
              ref={uploadSectionRef}
            >
              <SectionHeader
                title={
                  operation === "unlearning"
                    ? t("customUnlearningData")
                    : operation === "inject"
                      ? t("customInjectionData")
                      : t("customEditingData")
                }
                action={
                  <Button
                    variant="secondary"
                    icon={FileCode2}
                    onClick={() => setShowUpload((value) => !value)}
                  >
                    {showUpload ? t("hide") : t("uploadData")}
                  </Button>
                }
              />
              {showUpload ? (
                <DataUpload
                  key={`${operation}:${modality}`}
                  catalog={catalog}
                  seed={seed}
                  operation={operation}
                  modality={modality}
                  recommendedModel={
                    plan?.operation === operation ? plan.model_id : undefined
                  }
                  recommendedMethod={
                    plan?.operation === operation ? plan.methods[0] : undefined
                  }
                  onRegistered={(value) => {
                    applyConfiguration(value);
                    setPlan(null);
                  }}
                />
              ) : (
                <p className="section-description">
                  {operation === "inject"
                    ? t("customInjectionDataHint")
                    : operation === "edit"
                      ? t("customEditingDataHint")
                      : t("customUnlearningDataHint")}
                </p>
              )}
            </section>
          ) : null}
          <div className="execute-bar" hidden={workbenchMode !== "config"}>
            <span className={`readiness-pill readiness-${readiness.tone}`} role="status"><i aria-hidden="true" />{readiness.text}</span>
            <div className="execute-actions">
              <Button variant="secondary" icon={GitBranch} loading={composing} disabled={overridesDraft !== null || running} onClick={compose}>{t("preview")}</Button>
              <Button icon={Play} loading={running} disabled={runDisabled} title={runDisabled ? (composing ? t("preview") : planning ? t("generatePlan") : readiness.text) : t("runNow")} onClick={run}>{t("runNow")}</Button>
            </div>
          </div>
        </div>

        <TaskRail {...view} />
      </div>
      </div>
    </div>
  );
}
