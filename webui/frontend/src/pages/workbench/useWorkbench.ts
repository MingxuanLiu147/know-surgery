import { useI18n } from "../../i18n";
import type { Catalog } from "../../types";
import { useWorkbenchData } from "./useWorkbenchData";
import { useWorkbenchConfiguration } from "./useWorkbenchConfiguration";
import { useWorkbenchLifecycle } from "./useWorkbenchLifecycle";

export function useWorkbench() {
  const {language} = useI18n();
  const data = useWorkbenchData(language);
  const configuration = useWorkbenchConfiguration(data);
  const lifecycle = useWorkbenchLifecycle(configuration);
  const {
    t, overridesDraft, currentRun
  } = configuration;
  const {
    planning, composing, composeResult, reviewConfirmed
  } = lifecycle;
  const providerLabels: Record<string, string> = {
    local: t("plannerLocal"),
    openai: t("plannerOpenAI"),
    deepseek: t("plannerDeepSeek")
  };
  const planFieldLabels: Record<string, string> = {
    operation: t("operation"),
    model: t("model"),
    model_id: t("model"),
    dataset: t("dataset"),
    dataset_id: t("dataset"),
    method: t("method"),
    methods: t("method"),
    evaluation: t("evaluation"),
    evaluators: t("evaluation"),
    num_cases: language === "zh" ? "样本数" : "Sample count"
  };
  const runStatusLabels: Record<string, string> = {
    queued: t("queued"),
    running: t("running"),
    stopping: t("stopping"),
    succeeded: t("succeeded"),
    failed: t("failed"),
    stopped: t("stopped"),
    interrupted: t("interrupted")
  };
  const readiness = currentRun ? { tone: "started", text: `${t("runStarted")} · ${runStatusLabels[currentRun.status] || currentRun.status}` }
    : overridesDraft !== null ? { tone: "waiting", text: t("unappliedEdits") }
    : composeResult && !composeResult.valid ? { tone: "error", text: t("validationFailed") }
    : composeResult?.valid && reviewConfirmed ? { tone: "ready", text: t("readyToRun") }
    : composeResult?.valid ? { tone: "waiting", text: t("awaitingReview") }
    : { tone: "idle", text: t("notPreviewed") };
  const runDisabled = !composeResult?.valid || !reviewConfirmed || composing || planning || !!currentRun;

  return {
    ...configuration, ...lifecycle,
    providerLabels, planFieldLabels, runStatusLabels, readiness, runDisabled
  };
}

export type WorkbenchView = ReturnType<typeof useWorkbench> & { catalog: Catalog };
