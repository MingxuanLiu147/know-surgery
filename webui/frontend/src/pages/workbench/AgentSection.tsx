import { Bot, ChevronDown, ChevronRight, PencilLine, RefreshCw, Sparkles, Syringe } from "lucide-react";
import { Link } from "react-router-dom";
import { ProviderSettings } from "../../components/ProviderSettings";
import { AgentSession } from "../../components/AgentSession";
import { Button, OperationBadge, SectionHeader } from "../../components/ui";
import { displayTechnicalText, localizedSkillDescription, localizedSkillName } from "../../i18n";
import { defaultIntents, multimodalIntents } from "./presets";
import type { WorkbenchView } from "./useWorkbench";

export function AgentSection(view: WorkbenchView) {
  const {
    providers, skills, language, t, operation, modality, intent, setIntent, provider,
    setProvider, plan, setPlan, experiment, reviewedConfigHash, workbenchMode, setWorkbenchMode,
    showSkills, setShowSkills, selectedSkillIds, planExperiments, payload, applyConfiguration,
    applyLongTextPreset, planning, composeResult, reviewConfirmed, generatePlan, providerLabels,
    planFieldLabels
  } = view;
  return (
    <div id="panel-agent" role="tabpanel" aria-labelledby="mode-agent" hidden={workbenchMode !== "agent"}>
    <section className="panel agent-panel">
      <SectionHeader title={t("agentPlanner")} />
      <div className="agent-panel-content">

      <textarea
        className="intent-input"
        aria-label={t("intentPlaceholder")}
        value={intent}
        rows={4}
        placeholder={t("intentPlaceholder")}
        onChange={(event) => { setIntent(event.target.value); setPlan(null); }}
      />
      <div className="intent-presets" aria-label={t("intentPresets")}>
        <button type="button" onClick={() => { setIntent((modality === "multimodal" ? multimodalIntents : defaultIntents)[language][operation]); setPlan(null); }}><RefreshCw size={14} />{language === "zh" ? "恢复默认目标" : "Restore default request"}</button>
        {modality === "text" && <>
        <button
          type="button"
          onClick={() => applyLongTextPreset("inject")}
        >
          <Syringe size={14} />
          {t("longTextInjectionPreset")}
        </button>
        <button
          type="button"
          onClick={() => applyLongTextPreset("edit")}
        >
          <PencilLine size={14} />
          {t("longTextEditingPreset")}
        </button>
        </>}
      </div>
      <div className="agent-actions">
        <label className="compact-field">
          <span>{t("provider")}</span>
          <select
            value={provider}
            onChange={(event) => setProvider(event.target.value)}
          >
            {providers.map((item) => (
              <option
                value={item.id}
                key={item.id}
                disabled={!item.configured}
              >
                {providerLabels[item.id] || item.label}
                {item.configured ? "" : " · " + t("notConfigured")}
              </option>
            ))}
          </select>
        </label>
        <Button
          icon={Sparkles}
          loading={planning}
          disabled={intent.trim().length < 3}
          onClick={generatePlan}
        >
          {t("generatePlan")}
        </Button>
      </div>

      <ProviderSettings providers={providers} language={language} tools={view.agentTools} external={skills.length} />
      <AgentSession intent={intent} provider={provider} language={language} modality={modality}
        configuration={payload} previewHash={composeResult?.valid ? composeResult.preview_hash : undefined}
        reviewedConfigHash={reviewConfirmed ? reviewedConfigHash! : undefined}
        previewValid={!!composeResult?.valid} />
      <div className="planner-skills">
        <div className="planner-skills-header">
          <button
            type="button"
            aria-expanded={showSkills}
            onClick={() => setShowSkills((value) => !value)}
          >
            <Bot size={16} />
            <strong>{t("availableSkills")}</strong>
            <span>{skills.length}</span>
            {plan ? (
              <small>
                {selectedSkillIds.size} {t("selectedForPlan")}
              </small>
            ) : null}
            <ChevronDown
              className={showSkills ? "is-open" : ""}
              size={15}
            />
          </button>
          <Link to="/extensions">
            {t("viewRegistry")} <ChevronRight size={14} />
          </Link>
        </div>
        {showSkills && <p className="section-description">{language === "zh"
          ? "高亮项对应下面的建议流程；实际调用会显示在 Agent 执行记录中。"
          : "Highlighted skills belong to the suggested workflow below. Actual calls appear in the Agent execution trace."}</p>}
        {showSkills ? (
          <div className="planner-skill-list" role="list">
            {skills.map((skill) => {
              const selected = selectedSkillIds.has(skill.id);
              return (
                <span
                  role="listitem"
                  className={selected ? "is-selected" : ""}
                  key={skill.id}
                  title={`${displayTechnicalText(skill.id)}: ${localizedSkillDescription(
                    skill.id,
                    language,
                    skill.description
                  )}`}
                >
                  {localizedSkillName(skill.id, language)}
                </span>
              );
            })}
          </div>
        ) : null}
      </div>

      {plan ? (
        <div className="agent-plan">
          {plan.language && plan.language !== language ? <p className="section-description" role="status">{language === "zh"
            ? "这份计划的说明以英文生成。配置已保留；如需中文说明，请重新生成计划。"
            : "This plan's explanations were generated in Chinese. Its configuration is retained; generate a new plan for English explanations."}</p> : null}
          <div className="plan-summary">
            <div>
              <Bot size={18} />
              <strong>{plan.model_id}</strong>
              <span>{plan.methods.join(" + ")}</span>
            </div>
            <div>
              <OperationBadge operation={plan.operation} modality={plan.modality || modality} />
              <span className="case-count">
                {plan.configuration_limits?.max_samples != null
                  ? `${plan.configuration_limits.max_samples} ${t("cases")}`
                  : plan.configuration_limits?.max_steps != null
                    ? `${plan.configuration_limits.max_steps} ${language === "zh" ? "训练步" : "training steps"}`
                    : (language === "zh" ? "按配置执行" : "Configured scope")}
              </span>
            </div>
            <Button variant="secondary" onClick={() => { setWorkbenchMode("config"); window.requestAnimationFrame(() => document.getElementById("mode-config")?.focus()); }}>
              {t("reviewGeneratedConfig")} →
            </Button>
          </div>
          {planExperiments.length ? (
            <div className="plan-experiments">
              <span>{t("configuredPlanRecipes")}</span>
              <div>
                {planExperiments.map(([method, experimentId]) => (
                  <button
                    type="button"
                    aria-pressed={experiment === experimentId}
                    className={
                      experiment === experimentId ? "is-selected" : ""
                    }
                    key={method}
                    disabled={!plan.configurations?.[method]}
                    onClick={() => {
                      const configuration = plan.configurations?.[method];
                      if (configuration) applyConfiguration(configuration);
                    }}
                  >
                    <strong>{method}</strong>
                    <small>{displayTechnicalText(experimentId)}</small>
                  </button>
                ))}
              </div>
            </div>
          ) : null}
          <h3>{language === "zh" ? "建议流程" : "Suggested workflow"}</h3>
          <p className="section-description">{language === "zh"
            ? "按任务需要选择步骤，并非每项都要调用。已有可用样本时可跳过数据整理与构造，报告和复现命令按需生成。"
            : "Use the steps needed for this task. Ready-to-use cases can skip data preparation; reports and reproduction commands are optional."}</p>
          <ol className="skill-timeline">
            {plan.steps.map((step, index) => (
              <li key={step.skill}>
                <span className="skill-index">
                  {String(index + 1).padStart(2, "0")}
                </span>
                <div>
                  <strong title={displayTechnicalText(step.skill)}>{localizedSkillName(step.skill, language)}</strong>
                  {step.reason ? <small>{displayTechnicalText(step.reason)}</small> : null}
                </div>
                <ChevronRight size={15} />
              </li>
            ))}
          </ol>
          <div className="plan-rationale">
            <h3>{t("rationale")}</h3>
            {plan.reasoning.map((item) => (
              <div key={item.field}>
                <span>{planFieldLabels[item.field.toLowerCase()] || item.field}</span>
                <p>{displayTechnicalText(item.reason)}</p>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
    </section>
    </div>
  );
}
