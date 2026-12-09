import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { methodName, datasetName } from "../../components/RecipePicker";
import { DEFAULT_TEXT_MODEL, useDraftField } from "../../state/TaskDraft";
import { useI18n } from "../../i18n";
import type { ComposePayload } from "../../types";
import { defaultIntents, multimodalIntents, longTextIntents, parseOperation, isDefaultIntent, defaultTaskName, defaultRecipe } from "./presets";
import type { useWorkbenchData } from "./useWorkbenchData";

export function useWorkbenchConfiguration(data: ReturnType<typeof useWorkbenchData>) {
  const {
    catalog, demos, responseExamples
  } = data;
  const { language, t } = useI18n();
  const [searchParams] = useSearchParams();
  const [initialized, setInitialized] = useDraftField("initialized");
  const [operation, setOperation] = useDraftField("operation");
  const [modality, setModality] = useDraftField("modality");
  const [intent, setIntent] = useDraftField("intent");
  const [provider, setProvider] = useDraftField("provider");
  const [plan, setPlan] = useDraftField("plan");
  const [recipeId, setRecipeId] = useDraftField("recipeId");
  const [experiment, setExperiment] = useDraftField("experiment");
  const [model, setModel] = useDraftField("model");
  const [trainer, setTrainer] = useDraftField("trainer");
  const [datasets, setDatasets] = useDraftField("datasets");
  const [evaluation, setEvaluation] = useDraftField("evaluation");
  const [taskName, setTaskName] = useDraftField("taskName");
  const [seed, setSeed] = useDraftField("seed");
  const [smoke, setSmoke] = useDraftField("smoke");
  const [baseSelections, setBaseSelections] = useDraftField("baseSelections");
  const [overrides, setOverrides] = useDraftField("overrides");
  const [overridesDraft, setOverridesDraft] = useDraftField("overridesDraft");
  const previousOverrides = useRef(overrides);
  useEffect(() => {
    if (previousOverrides.current !== overrides) {
      setOverridesDraft(null);
      previousOverrides.current = overrides;
    }
  }, [overrides, setOverridesDraft]);
  const parameterEdit = useMemo(() => {
    if (overridesDraft === null) return { value: overrides, error: "" };
    try {
      const value: unknown = JSON.parse(overridesDraft);
      if (!value || Array.isArray(value) || typeof value !== "object") throw new Error();
      return { value: value as Record<string, unknown>, error: "" };
    } catch {
      return { value: null, error: language === "zh" ? "请输入 JSON 对象，例如 {\"trainer.args.learning_rate\": 0.0001}。" : "Enter a JSON object, such as {\"trainer.args.learning_rate\": 0.0001}." };
    }
  }, [overridesDraft, overrides, language]);
  const [composeSnapshot, setComposeSnapshot] = useDraftField("composeSnapshot");
  const [reviewedConfigHash, setReviewedConfigHash] = useDraftField("reviewedConfigHash");
  const [currentRun, setCurrentRun] = useDraftField("currentRun");
  const [agentTrace] = useDraftField("agentTrace");
  const [workbenchMode, setWorkbenchMode] = useState<"config" | "agent">("config");
  const [codeTab, setCodeTab] = useState<"command" | "resolved">("command");
  const [showUpload, setShowUpload] = useState(
    searchParams.get("upload") === "1"
  );
  const [showSkills, setShowSkills] = useState(false);
  const uploadSectionRef = useRef<HTMLElement>(null);
  const plannedOperation = useRef<string | null>(null);
  const configuredScope = useRef(initialized ? `${operation}:${modality}` : null);
  useEffect(() => {
    const requestedOperation = parseOperation(searchParams.get("operation"));
    if (requestedOperation) setOperation(requestedOperation);
    if (
      searchParams.get("upload") === "1" &&
      requestedOperation
    ) {
      setShowUpload(true);
    }
  }, [searchParams]);

  useEffect(() => {
    if (!showUpload || !catalog) return;
    const frame = window.requestAnimationFrame(() => {
      uploadSectionRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "start"
      });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [catalog, operation, showUpload]);

  useEffect(() => {
    if (!catalog) return;
    const scope = `${operation}:${modality}`;
    if (configuredScope.current === scope) return;
    configuredScope.current = scope;
    setInitialized(true);
    // An explicit plan already supplied the configuration for this change.
    if (plannedOperation.current === `${operation}:${modality}`) {
      plannedOperation.current = null;
      return;
    }
    setOverrides({});
    setBaseSelections({});
    setPlan(null);
    setSmoke(modality === "multimodal");
    const firstRecipe = defaultRecipe(catalog, operation, modality);
    setRecipeId(firstRecipe?.id || "");
    const experimentId = operation === "unlearning" ? "unlearn/multimodal/mllmu_npo_rt_qwen25vl3b"
      : operation === "edit" ? "edit/multimodal/vlkeb_llava15_main" : "";
    setExperiment(!firstRecipe && modality === "multimodal" && catalog.experiments.some(item => item.id === experimentId) ? experimentId : "");
    const firstModel =
      catalog.models.find(
        (item) => item.modality === modality && item.id === (modality === "text" ? DEFAULT_TEXT_MODEL : "Qwen2.5-VL-3B")
      ) || catalog.models.find((item) => item.modality === modality);
    setModel(firstRecipe?.model || firstModel?.id || "");
    setTrainer(firstRecipe?.trainer || catalog.trainers[operation].find((item) => item.modality === modality)?.id || "");
    setEvaluation(
      firstRecipe?.evaluation || (modality === "multimodal" ? (operation === "edit" ? "mm_edit" : "") : catalog.evaluations.includes(
        operation === "unlearning" ? "tofu" : operation
      )
        ? operation === "unlearning"
          ? "tofu"
          : operation
        : catalog.evaluations[0] || "")
    );
    const operationDatasets = catalog.datasets.filter((item) =>
      item.operations.includes(operation) && item.modality === modality
    );
    if (firstRecipe) {
      setDatasets(firstRecipe.datasets);
    } else if (operation === "unlearning") {
      setDatasets({
        forget:
          operationDatasets.find((item) =>
            item.id.toLowerCase().includes("forget")
          )?.id || "",
        retain:
          operationDatasets.find((item) =>
            item.id.toLowerCase().includes("retain")
          )?.id || ""
      });
    } else {
      setDatasets({
        [operation === "inject" ? "train" : "edit"]:
          operationDatasets[0]?.id || ""
      });
    }
    setTaskName(defaultTaskName(operation));
    setComposeSnapshot(null);
    setCurrentRun(null);
  }, [operation, modality, catalog]);

  useEffect(() => {
    setIntent((current) => {
      if (modality === "text" && operation !== "unlearning" &&
          Object.values(longTextIntents).some(group => group[operation] === current)) return longTextIntents[language][operation];
      return !current || isDefaultIntent(current)
        ? (modality === "multimodal" ? multimodalIntents : defaultIntents)[language][operation]
        : current;
    });
  }, [language, operation, modality]);

  const recipes = useMemo(
    () =>
      catalog?.recipes.filter(
        (item) => item.operation === operation && (item.modality || "text") === modality && item.default_runnable
      ) || [],
    [catalog, operation, modality]
  );

  const selectedSkillIds = useMemo(
    () => new Set(plan?.steps.map((step) => step.skill) || []),
    [plan]
  );

  const planExperiments = useMemo(
    () =>
      Object.entries(plan?.experiments || {}).filter(
        (entry): entry is [string, string] => Boolean(entry[1])
      ),
    [plan]
  );

  const selectedRecipe = catalog?.recipes.find(item => item.id === recipeId);
  const selectedModel = baseSelections.model || selectedRecipe?.model || model;
  const selectedTrainer = baseSelections.trainer || selectedRecipe?.trainer || trainer;
  const selectedDatasets = baseSelections.datasets || selectedRecipe?.datasets || datasets;
  const responseExample = useMemo(
    () => modality === "text" ? responseExamples.find((item) =>
      item.operation === operation && item.model === selectedModel &&
      methodName(item.method) === methodName(selectedTrainer) &&
      datasetName({ example: item.dataset }) === datasetName(selectedDatasets)
    ) : undefined,
    [operation, responseExamples, modality, selectedModel, selectedTrainer, selectedDatasets]
  );
  const relatedDemos = demos.filter(demo => demo.result.operation === operation &&
    demo.recipe_id === recipeId && selectedRecipe && selectedModel === selectedRecipe.model &&
    selectedTrainer === selectedRecipe.trainer && JSON.stringify(selectedDatasets) === JSON.stringify(selectedRecipe.datasets));

  const payload = useMemo<ComposePayload>(() => {
    const base: ComposePayload = {
      operation,
      modality,
      task_name: taskName,
      seed,
      smoke,
      overrides
    };
    if (recipeId) return { ...base, ...baseSelections, recipe_id: recipeId };
    if (experiment) return { ...base, ...baseSelections, experiment };
    return {
      ...base,
      model,
      trainer,
      datasets,
      evaluation: evaluation || null
    };
  }, [
    operation,
    modality,
    taskName,
    seed,
    smoke,
    recipeId,
    experiment,
    model,
    trainer,
    datasets,
    evaluation,
    overrides,
    baseSelections
  ]);

  const applyConfiguration = (value: ComposePayload) => {
    const nextModality = value.modality || "text";
    if (operation !== value.operation || modality !== nextModality) {
      plannedOperation.current = `${value.operation}:${nextModality}`;
    }
    setOperation(value.operation); setModality(nextModality);
    setRecipeId(value.recipe_id || ""); setExperiment(value.recipe_id ? "" : value.experiment || "");
    setModel(value.model || ""); setTrainer(value.trainer || "");
    setDatasets(value.datasets || {}); setEvaluation(value.evaluation || "");
    setTaskName(value.task_name); setSeed(value.seed); setSmoke(value.smoke);
    setOverrides(value.overrides || {});
    const registered = catalog?.recipes.find(item => item.id === value.recipe_id);
    const selections = { model: value.model, trainer: value.trainer, datasets: value.datasets, evaluation: value.evaluation };
    setBaseSelections(Object.fromEntries(Object.entries(selections).filter(([key, selected]) =>
      selected !== undefined && (!registered || JSON.stringify(selected) !== JSON.stringify(registered[key as keyof typeof selections]))
    )));
    setComposeSnapshot(null); setCurrentRun(null);
  };

  const applyLongTextPreset = (nextOperation: "inject" | "edit") => {
    const presetId = nextOperation === "edit"
      ? "builtin-unke-anyedit-qwen25-7b"
      : "builtin-alpaca-loreft-qwen25-7b";
    const preset = catalog?.recipes.find((item) => item.id === presetId && item.default_runnable);
    if (!preset) return;
    applyConfiguration({
      operation: nextOperation,
      modality: "text",
      recipe_id: preset.id,
      model: preset.model,
      trainer: preset.trainer,
      datasets: preset.datasets,
      evaluation: preset.evaluation,
      task_name: defaultTaskName(nextOperation),
      seed,
      smoke: false,
      overrides: nextOperation === "edit" ? { max_edits: 1 } : {}
    });
    setIntent(longTextIntents[language][nextOperation]);
    setPlan(null);
  };

  return {
    ...data,
    language, t, operation, setOperation, modality, setModality, intent, setIntent, provider,
    setProvider, plan, setPlan, recipeId, setRecipeId, experiment, setExperiment, model, setModel,
    trainer, setTrainer, datasets, setDatasets, evaluation, setEvaluation, taskName, setTaskName, seed,
    setSeed, smoke, setSmoke, baseSelections, setBaseSelections, overrides, setOverrides,
    overridesDraft, setOverridesDraft, parameterEdit, composeSnapshot, setComposeSnapshot,
    reviewedConfigHash, setReviewedConfigHash, currentRun, setCurrentRun, agentTrace, workbenchMode,
    setWorkbenchMode, codeTab, setCodeTab, showUpload, setShowUpload, showSkills, setShowSkills,
    uploadSectionRef, recipes, selectedSkillIds, planExperiments, selectedRecipe, responseExample,
    relatedDemos, payload, applyConfiguration, applyLongTextPreset
  };
}
