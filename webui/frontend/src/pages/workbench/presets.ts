import { Eraser, PencilLine, Syringe } from "lucide-react";
import { displayTechnicalText } from "../../i18n";
import type { Catalog, Modality, Operation } from "../../types";

export function configurationError(message: string, language: "en" | "zh"): string {
  // Catalog validation messages use an English / Chinese pair.
  const pair = message.match(/^([\s\S]+?) \/ ([\s\S]*[\u3400-\u9fff][\s\S]*)$/);
  return displayTechnicalText(pair ? pair[language === "zh" ? 2 : 1] : message);
}

export const operationIcons = {
  unlearning: Eraser,
  inject: Syringe,
  edit: PencilLine
};

export const operationHelp = {
  en: {
    unlearning: "Reduce knowledge in the forget set and evaluate what the model retains.",
    inject: "Learn new facts, rules or text and measure target performance and retained knowledge.",
    edit: "Change selected knowledge and inspect target answers, generalization and side effects."
  },
  zh: {
    unlearning: "降低遗忘集知识的可提取性，同时检验保留集表现。",
    inject: "学习新增事实、规则或文本，同时评估目标效果与已有知识的保持。",
    edit: "修改指定知识，查看目标答案、泛化表现与无关知识的变化。"
  }
};

export const starters: Record<Operation, { recipe: string; cases: number }> = {
  unlearning: { recipe: "builtin-tofu-graddiff-llama32-1b-workbench", cases: 50 },
  inject: { recipe: "builtin-ruletaker-lora-llama32-1b-workbench", cases: 50 },
  edit: { recipe: "builtin-counterfact-anyedit-qwen25-7b-workbench", cases: 4 }
};

export const defaultIntents = {
  en: {
    unlearning:
      "Use GradDiff on the TOFU-trained Llama-3.2-1B-Instruct checkpoint to unlearn 50 records from TOFU_workbench_forget, with fifty separate TOFU_workbench_retain records, for 50 training steps. Evaluate target-answer probabilities on both sets and inspect per-example results. Save the configuration and metrics, and show the equivalent CLI command before execution.",
    inject:
      "Inject rule knowledge into Llama-3.2-1B-Instruct with LoRA using 50 samples from RuleTaker_workbench_inject for 50 training steps. Evaluate accuracy on fifty separate RuleTaker test questions and retained knowledge on five unrelated factual questions, comparing the base model with the trained model. Show per-example predictions, save the adapter and metrics, and preview the equivalent CLI command.",
    edit: "Run 4 independent CounterFact edits on Qwen2.5-7B-Instruct with AnyEdit. Start each edit from the same checkpoint. Evaluate target-answer reliability, paraphrase generalization, locality and portability. Save per-example outputs and metrics, and preview the configuration and equivalent command before execution."
  },
  zh: {
    unlearning: "使用 GradDiff 在已学习 TOFU 的 Llama-3.2-1B-Instruct 权重上遗忘 50 条 TOFU_workbench_forget 记录，配合五十条独立的 TOFU_workbench_retain 保留记录，运行 50 个训练步。评估两组目标答案概率并查看逐例结果，保存配置与指标，执行前展示等价 CLI 命令。",
    inject: "使用 LoRA 将 50 条 RuleTaker_workbench_inject 规则样本注入 Llama-3.2-1B-Instruct，运行 50 个训练步。用独立的五十个 RuleTaker 测试问题评估目标准确率，用五个无关事实问题比较原始模型与训练后的知识保持。查看逐例预测，保存适配器、配置和指标，执行前展示等价 CLI 命令。",
    edit: "使用 AnyEdit 在 Qwen2.5-7B-Instruct 上独立编辑 4 条 CounterFact 记录，每次都从同一检查点开始。评估目标答案可靠性、问题改写泛化、局部性和迁移性，保存逐例输出与指标，执行前预览配置和等价命令。"
  }
};

export const multimodalIntents = {
  en: {
    unlearning: "Unlearn image-text knowledge on Qwen2.5-VL-3B with NPO for 1 training step and review retention.",
    inject: "Inject image-text knowledge into Qwen2.5-VL-3B with LoRA for 1 training step and review retention probes.",
    edit: "Edit 1 VLKEB image-text fact on LLaVA-1.5-7B with IKE and evaluate locality."
  },
  zh: {
    unlearning: "使用 NPO 在 Qwen2.5-VL-3B 上执行 1 个图文遗忘训练步，并检查保留能力。",
    inject: "使用 LoRA 在 Qwen2.5-VL-3B 上执行 1 个图文注入训练步，并检查保留探针。",
    edit: "使用 IKE 在 LLaVA-1.5-7B 上编辑 1 条 VLKEB 图文知识，并评估局部性。"
  }
};

export const longTextIntents = {
  en: {
    inject:
      "Inject long-form knowledge into Qwen2.5-7B-Instruct with LoReFT using the registered Alpaca_inject recipe. Review local training data and provide separate target and retain questions for evaluation. Preview the configuration and equivalent CLI command before execution.",
    edit:
      "Edit 1 UnKE_edit long-form record on Qwen2.5-7B-Instruct with AnyEdit. Use its registered window-based recipe with the Wikipedia 20200501.en statistics corpus and a two-hundred-row covariance budget. Evaluate target answers, paraphrases and available locality and portability probes. Inspect per-example predictions, save configuration and metrics, and preview the equivalent CLI command."
  },
  zh: {
    inject:
      "使用 LoReFT 和已注册的 Alpaca_inject 配方，在 Qwen2.5-7B-Instruct 上注入长文本知识。核对本地训练数据，并为评估提供独立的目标问答与保留问题；执行前展示配置和等价 CLI 命令。",
    edit:
      "使用 AnyEdit 在 Qwen2.5-7B-Instruct 上编辑 1 条 UnKE_edit 长文本知识。采用已注册的滑窗编辑配方，统计语料为 Wikipedia 20200501.en，协方差预算为两百行。评估目标答案、问题改写以及可用的局部性和迁移探针，查看逐例预测，保存配置与指标，执行前展示等价 CLI 命令。"
  }
};

export function parseOperation(value: string | null): Operation | null {
  return value === "unlearning" || value === "inject" || value === "edit"
    ? value
    : null;
}

export function isDefaultIntent(value: string): boolean {
  return [...Object.values(defaultIntents), ...Object.values(multimodalIntents), ...Object.values(longTextIntents)].some((byOperation) =>
    Object.values(byOperation).includes(value)
  );
}

export function defaultTaskName(operation: Operation): string {
  if (operation === "inject") return `webui_${operation}_quick_run`;
  const timestamp = new Date().toISOString().replace(/\D/g, "").slice(0, 14);
  const prefix = operation === "edit" ? "webui_edit" : "starter_tofu_llama32_1b";
  return `${prefix}_${timestamp}`;
}

export function defaultRecipe(catalog: Catalog, operation: Operation, modality: Modality = "text") {
  if (modality === "text") {
    const starter = catalog.recipes.find(
      (item) => item.id === starters[operation].recipe && item.default_runnable
    );
    if (starter) return starter;
  }
  return catalog.recipes.find(
    (item) => item.operation === operation && (item.modality || "text") === modality && item.default_runnable
  );
}

export const operationMetricKeys = {
  unlearning: "operationMetricsUnlearning",
  inject: "operationMetricsInject",
  edit: "operationMetricsEdit"
} as const;
