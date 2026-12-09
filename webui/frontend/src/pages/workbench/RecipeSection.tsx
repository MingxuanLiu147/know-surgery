import { CheckCircle2, ChevronRight, CircleAlert, Code2, FileCode2, FlaskConical } from "lucide-react";
import { Link } from "react-router-dom";
import { RecipePicker } from "../../components/RecipePicker";
import { ConfigurationReview } from "../../components/ConfigurationReview";
import { Button, CopyButton, InlineError, ModalityBadge, SectionHeader } from "../../components/ui";
import { displayTechnicalText } from "../../i18n";
import { configurationError } from "./presets";
import type { WorkbenchView } from "./useWorkbench";

export function RecipeSection(view: WorkbenchView) {
  const {
    catalog, language, t, operation, modality, setPlan, recipeId, setRecipeId, experiment,
    setExperiment, model, setModel, trainer, setTrainer, datasets, setDatasets, evaluation,
    setEvaluation, taskName, setTaskName, seed, setSeed, smoke, setSmoke, baseSelections,
    setBaseSelections, overrides, setOverrides, overridesDraft, setOverridesDraft, parameterEdit,
    setComposeSnapshot, setReviewedConfigHash, currentRun, workbenchMode, codeTab, setCodeTab, recipes,
    composeResult, reviewConfirmed, reviewedCommand, runStatusLabels
  } = view;
  return (
    <div id="panel-config" role="tabpanel" aria-labelledby="mode-config" hidden={workbenchMode !== "config"}>
    <section className="panel recipe-panel">
      <SectionHeader
        title={language === "zh" ? "模型与方法" : "Model and method"}
        action={<ModalityBadge modality={modality} />}
      />
      {recipeId && !experiment && !Object.values(baseSelections).some(Boolean) ? <RecipePicker
        recipes={recipes} value={recipeId}
        onChange={selected => {
          setRecipeId(selected.id); setExperiment(""); setPlan(null);
          setModel(selected.model); setTrainer(selected.trainer);
          setDatasets(selected.datasets); setEvaluation(selected.evaluation || "");
          setOverrides({}); setOverridesDraft(null); setBaseSelections({});
          setComposeSnapshot(null); setSmoke(false);
        }}
        onCustomize={() => {
          const selected = recipes.find(item => item.id === recipeId);
          if (selected) {
            setModel(selected.model); setTrainer(selected.trainer);
            setDatasets(selected.datasets); setEvaluation(selected.evaluation || "");
          }
          setRecipeId(""); setExperiment(""); setBaseSelections({}); setPlan(null);
        }} /> : null}
      <details className="recipe-advanced" open={!recipeId || !!experiment || Object.values(baseSelections).some(Boolean)}>
        <summary>{language === "zh" ? "配方与任务参数" : "Recipe and task parameters"}</summary>
      <div className="form-grid">
        <label className="field field-wide">
          <span>{t("recipe")}</span>
          <select
            value={experiment ? "__agent__" : recipeId || "__manual__"}
            onChange={(event) => {
              const value = event.target.value;
              setExperiment(value.startsWith("experiment:") ? value.slice(11) : "");
              setRecipeId(value.startsWith("experiment:") || value === "__manual__" || value === "__agent__" ? "" : value);
              setOverrides({});
              setBaseSelections({});
              if (value === "__manual__" && recipeId) {
                const selected = catalog.recipes.find(item => item.id === recipeId);
                if (selected) {
                  setModel(selected.model); setTrainer(selected.trainer);
                  setDatasets(selected.datasets); setEvaluation(selected.evaluation || "");
                }
              }
              setComposeSnapshot(null);
            }}
          >
            {experiment ? (
              <option value="__agent__">
                {t("agentRecipe")} · {displayTechnicalText(experiment)}
              </option>
            ) : null}
            {recipes.map((recipe) => (
              <option key={recipe.id} value={recipe.id}>
                {recipe.model} · {recipe.trainer?.split("/").at(-1)} · {modality === "multimodal" ? (language === "zh" ? "图文" : "Image + Text") : (language === "zh" ? "文本" : "Text")}
              </option>
            ))}
            {modality === "multimodal" ? catalog.experiments.filter((item) => item.operation === operation && item.modality === modality).map((item) => (
              <option key={item.id} value={`experiment:${item.id}`}>{displayTechnicalText(item.id)} · {language === "zh" ? "图文" : "Image + Text"}</option>
            )) : null}
            <option value="__manual__">{t("manualComposition")} · {modality === "multimodal" ? (language === "zh" ? "图文" : "Image + Text") : (language === "zh" ? "文本" : "Text")}</option>
          </select>
        </label>
        {!recipeId && !experiment ? (
          <>
            <label className="field">
              <span>{t("model")}</span>
              <select
                value={model}
                onChange={(event) => setModel(event.target.value)}
              >
                {catalog.models
                  .filter((item) => item.modality === modality)
                  .map((item) => (
                    <option value={item.id} key={item.id}>
                      {item.id}
                    </option>
                  ))}
              </select>
            </label>
            <label className="field">
              <span>{t("method")}</span>
              <select
                value={trainer}
                onChange={(event) => setTrainer(event.target.value)}
              >
                {catalog.trainers[operation].filter((item) => item.modality === modality).map((item) => (
                  <option value={item.id} key={item.id}>
                    {item.id.split("/").at(-1)}
                  </option>
                ))}
              </select>
            </label>
            {Object.entries(datasets).map(([role, value]) => (
              <label className="field" key={role}>
                <span>
                  {t("dataset")} · {role}
                </span>
                <select
                  value={value}
                  onChange={(event) =>
                    setDatasets((current) => ({
                      ...current,
                      [role]: event.target.value
                    }))
                  }
                >
                  {catalog.datasets
                    .filter((item) =>
                      item.operations.includes(operation) && item.modality === modality &&
                      (operation !== "unlearning" || !item.unlearning_role || item.unlearning_role === role)
                    )
                    .map((item) => (
                      <option value={item.id} key={item.id}>
                        {displayTechnicalText(item.id)}
                      </option>
                    ))}
                </select>
              </label>
            ))}
            <label className="field">
              <span>{t("evaluation")}</span>
              <select
                value={evaluation}
                onChange={(event) => setEvaluation(event.target.value)}
              >
                {modality === "multimodal" && operation !== "edit" ? <option value="">{language === "zh" ? "使用该多模态路线的探针" : "Use multimodal route probes"}</option> : null}
                {catalog.evaluations.filter((item) => {
                  const support = catalog.evaluation_support?.find(entry => entry.id === item);
                  return support ? support.modality === modality && support.operations.includes(operation)
                    : modality === "text" ? !item.startsWith("mm_") : operation === "edit" && item.startsWith("mm_edit");
                }).map((item) => (
                  <option value={item} key={item}>
                    {item}
                  </option>
                ))}
              </select>
            </label>

          </>
        ) : null}
        <label className="field field-wide">
          <span>{t("taskName")}</span>
          <input
            value={taskName}
            onChange={(event) => setTaskName(event.target.value)}
          />
        </label>
        <label className="field">
          <span>{t("seed")}</span>
          <input
            type="number"
            min={0}
            value={seed}
            onChange={(event) => setSeed(Number(event.target.value))}
          />
        </label>
        <label className="toggle-field">
          <input
            type="checkbox"
            checked={smoke}
            onChange={(event) => setSmoke(event.target.checked)}
          />
          <span className="toggle-track" aria-hidden="true" />
          <span>{t(operation === "edit" ? "limitEdits" : "limitSteps")}</span>
        </label>
      </div>

      </details>
      <details className="parameter-editor">
        <summary>{language === "zh" ? "参数与本地路径" : "Parameters and local paths"}</summary>
        <label className="field field-wide">
          <span>{language === "zh" ? "参数覆盖（JSON）" : "Parameter overrides (JSON)"}</span>
          <textarea rows={7} spellCheck={false}
            aria-invalid={!!parameterEdit.error}
            aria-describedby="parameter-editor-help"
            value={overridesDraft ?? JSON.stringify(overrides, null, 2)}
            onChange={event => setOverridesDraft(event.target.value)} />
        </label>
        <p id="parameter-editor-help" className="section-description">{language === "zh"
          ? "可调整学习率、方法参数及模型／数据路径。字段使用 Hydra 参数名；应用后重新预览。操作、模型类型和输出目录由任务配置管理。"
          : "Adjust learning rate, method settings, and model/data paths using Hydra keys. Apply changes, then preview again. Task fields manage the operation, model type, and output directory."}</p>
        {parameterEdit.error && <InlineError message={parameterEdit.error} />}
        <Button variant="secondary" disabled={overridesDraft === null || !parameterEdit.value}
          onClick={() => { if (parameterEdit.value) { setOverrides(parameterEdit.value); setOverridesDraft(null); setComposeSnapshot(null); } }}>
          {language === "zh" ? "应用参数" : "Apply parameters"}
        </Button>
        {overridesDraft !== null && <Button variant="ghost" onClick={() => setOverridesDraft(null)}>
          {language === "zh" ? "恢复已应用参数" : "Restore applied parameters"}
        </Button>}
      </details>

      {composeResult?.preflight && <ConfigurationReview key={composeResult.preflight.review_hash}
        report={composeResult.preflight} language={language} confirmed={reviewConfirmed}
        onConfirm={checked => setReviewedConfigHash(checked ? composeResult.preflight!.review_hash : null)}
        onApply={changes => { setOverrides(old => ({ ...old, ...changes })); setComposeSnapshot(null); setReviewedConfigHash(null); }} />}

      {composeResult && !composeResult.valid && (
        <InlineError message={configurationError(composeResult.stderr, language) || (language === "zh" ? "配置未通过校验，请调整参数后重新预览。" : "Configuration validation failed. Update the parameters and preview again.")} />
      )}
      {composeResult?.model_sources?.length ? <details className="source-details">
        <summary>{language === "zh" ? "已匹配本地模型文件" : "Local model files located"}</summary>
        <p className="section-description">{language === "zh"
          ? "模型来源已解析为本地目录，预览命令和实际执行使用同一路径。"
          : "Model sources resolve to local directories. Preview and execution use the same paths."}</p>
        <dl className="metadata-grid">
          {composeResult.model_sources.map((source) => <div key={source.component}>
            <dt>{({model: language === "zh" ? "模型" : "Model", tokenizer: language === "zh" ? "分词器" : "Tokenizer", processor: language === "zh" ? "处理器" : "Processor"} as Record<string, string>)[source.component] || source.component} · {source.source}</dt><dd className="mono">{source.path}</dd>
          </div>)}
        </dl>
      </details> : null}
      {composeResult ? (
        <div
          className={
            "compose-output " +
            (composeResult.valid ? "compose-valid" : "compose-invalid")
          }
        >
          <div className="code-tabs">
            <div role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={codeTab === "command"}
                className={codeTab === "command" ? "active" : ""}
                onClick={() => setCodeTab("command")}
              >
                <Code2 size={15} /> {t("command")}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={codeTab === "resolved"}
                className={codeTab === "resolved" ? "active" : ""}
                onClick={() => setCodeTab("resolved")}
              >
                <FileCode2 size={15} /> {t("resolved")}
              </button>
            </div>
            <div className="compose-status">
              {composeResult.valid ? (
                <>
                  <CheckCircle2 size={15} />
                  {language === "zh" ? "配置检查通过" : "Configuration checked"}
                </>
              ) : (
                <>
                  <CircleAlert size={15} />
                  {language === "zh" ? "配置需要调整" : "Configuration needs attention"}
                </>
              )}
              <CopyButton
                text={
                  codeTab === "command"
                    ? reviewedCommand
                    : composeResult.resolved_config
                }
              />
            </div>
          </div>
          <pre>
            <code>
              {codeTab === "command"
                ? reviewedCommand
                : composeResult.resolved_config || composeResult.stderr}
            </code>
          </pre>
        </div>
      ) : null}

      {currentRun ? (
        <div className="run-started">
          <FlaskConical size={18} />
          <div>
            <strong>{displayTechnicalText(currentRun.task_name)}</strong>
            <span>
              {runStatusLabels[currentRun.status] || currentRun.status} ·{" "}
              {currentRun.id}
            </span>
          </div>
          <Link to={"/runs?selected=" + currentRun.id}>
            {t("runs")} <ChevronRight size={15} />
          </Link>
        </div>
      ) : null}
    </section>

    </div>
  );
}
