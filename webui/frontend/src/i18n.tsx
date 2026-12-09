import { en } from "./locales/en";
import { zh } from "./locales/zh";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode
} from "react";

export type Language = "en" | "zh";

const messages = { en, zh } as const;

const skillNamesZh: Record<string, string> = {
  "add-dataset": "添加数据集",
  "add-model": "添加模型",
  "add-multimodal-case": "添加图文样本",
  "aggregate-results": "汇总结果",
  "batch-sweep": "批量运行",
  "build-cases": "构造样本",
  "compare-methods": "比较方法",
  "debug-ui": "检查界面",
  "generate-report": "生成报告",
  "inspect-repo": "检查项目",
  "normalize-knowledge": "整理数据",
  "plan-surgery": "拟定计划",
  "release-checklist": "检查发布配置",
  "reproduce-run": "提取复现命令",
  "run-edit": "执行编辑",
  "run-inject": "执行注入",
  "run-unlearn": "执行遗忘",
  "setup-env": "检查环境",
  "smoke-test": "检查配置与输入"
};

export function localizedSkillName(id: string, language: Language): string {
  return language === "zh" ? skillNamesZh[id] || displayTechnicalText(id) : displayTechnicalText(id);
}

const skillDescriptionsZh: Record<string, string> = {
  "add-dataset":
    "按照规范知识数据契约添加或校验数据集，并保留来源和许可证信息。",
  "add-model":
    "添加模型配置与适配器，并检查所选方法需要的层映射和接口。",
  "add-multimodal-case":
    "校验并注册图文知识用例及其探针，缺失或不可读的图像会直接报错。",
  "aggregate-results":
    "校验并聚合已完成运行的机器可读指标，不从日志猜测指标，也不以零填补缺失值。",
  "batch-sweep":
    "将已校验的手术计划展开为兼容的方法与随机种子运行清单。",
  "build-cases":
    "从规范化知识记录构造特定操作的运行用例和副作用评估探针。",
  "compare-methods":
    "在严格公平性契约下比较已完成方法，并准备排行榜和图表数据。",
  "debug-ui":
    "检查界面健康状态、命令等价性、交互状态和结果渲染。",
  "generate-report":
    "根据已校验计划、轨迹和聚合结果生成 Markdown 与 JSON 报告。",
  "inspect-repo":
    "查看仓库入口、注册配置、运行配方和技能。",
  "normalize-knowledge":
    "校验 TXT、JSON、JSONL 或 CSV，并转换为规范知识记录格式。",
  "plan-surgery":
    "将自然语言知识更新请求转换为包含模型、方法、数据和评估设置的执行计划。",
  "release-checklist":
    "检查代码入口、依赖、许可证、数据格式和发布资料。",
  "reproduce-run":
    "从运行产物重建完整命令、解析后配置和环境引用。",
  "run-edit":
    "通过统一入口预览并执行已注册的知识编辑计划。",
  "run-inject":
    "通过统一入口预览并执行已注册的知识注入计划。",
  "run-unlearn":
    "通过统一入口预览并执行已注册的知识遗忘计划，并保留副作用评估。",
  "setup-env":
    "检查并记录 Python、CUDA、GPU、软件包和本地模型缓存环境。",
  "smoke-test":
    "组合运行配置，并按计划使用所选模型处理最多两条记录。"
};

export function displayTechnicalText(value: string): string {
  return value;
}

const resultReasons: Record<string, { en: string; zh: string }> = {
  before_not_recorded: { en: "The model response before the update was not recorded.", zh: "未记录更新前的模型回答。" },
  response_not_recorded: { en: "The model response was not recorded.", zh: "未记录模型回答。" },
  responses_not_recorded: { en: "The model responses before and after the update were not recorded.", zh: "未记录更新前后的模型回答。" },
  after_not_recorded: { en: "The model response after the update was not recorded.", zh: "未记录更新后的模型回答。" },
  missing_component_metrics: { en: "The overall score requires component metrics that are missing.", zh: "缺少计算综合得分所需的分项指标。" },
  missing_portability_inputs: { en: "No transfer questions were provided for evaluation.", zh: "未提供用于评测迁移性的问答。" },
  missing_locality_inputs: { en: "No locality questions were provided for evaluation.", zh: "未提供用于评测局部性的问答。" },
  missing_rephrase_prompts: { en: "No rephrased questions were provided for evaluation.", zh: "未提供用于评测泛化性的改写问题。" },
  missing_reliability_inputs: { en: "No target questions were provided for evaluation.", zh: "未提供用于评测目标效果的问答。" },
  semantic_model_not_configured: { en: "No model was configured to measure semantic similarity.", zh: "未配置用于计算语义相似度的模型。" },
  missing_original_model: { en: "The original model was not available for comparison.", zh: "未提供用于对照的原始模型。" },
  missing_pre_edit_baseline: { en: "No baseline before editing was recorded.", zh: "未记录编辑前的基线结果。" },
  missing_tokenizer: { en: "The tokenizer required for this evaluation was unavailable.", zh: "缺少此项评测所需的分词器。" },
  missing_processor: { en: "The image-text processor required for this evaluation was unavailable.", zh: "缺少此项评测所需的图文处理器。" },
  missing_tokenizer_or_edit_data: { en: "The tokenizer or editing data required for evaluation was unavailable.", zh: "缺少评测所需的分词器或编辑数据。" },
  missing_long_form_pairs: { en: "No long-form answers and references were available for comparison.", zh: "没有可用于比较的长文本回答与参考答案。" },
  missing_mmlu_probes: { en: "No MMLU questions were provided for evaluation.", zh: "未提供 MMLU 评测问题。" },
  no_valid_eval_samples: { en: "No valid evaluation samples were available.", zh: "没有可用的评测样本。" },
  no_valid_benchmark_samples: { en: "No valid benchmark samples were available.", zh: "没有可用的基准评测样本。" },
  no_valid_reference_samples: { en: "No valid reference samples were available.", zh: "没有可用的对照评测样本。" },
  no_evaluable_response_tokens: { en: "No answer tokens were available for scoring.", zh: "没有可用于评分的回答词元。" },
  original_score_non_positive: { en: "The original score is zero or negative, so a retention ratio cannot be calculated.", zh: "原始得分为零或负数，无法计算保留比例。" }
};

export function resultReasonText(reason: string, language: Language): string {
  return resultReasons[reason]?.[language] || (language === "zh"
    ? "此项记录不完整，可展开详情查看原始说明。"
    : "This item has incomplete information. Expand the details to see the recorded reason.");
}

export function localizedSkillDescription(
  id: string,
  language: Language,
  fallback: string
): string {
  return displayTechnicalText(
    language === "zh"
      ? skillDescriptionsZh[id] || fallback
      : id === "smoke-test"
        ? "Compose the configuration and use the selected model to process up to two records."
        : fallback
  );
}

export function uiErrorMessage(error: unknown, language: Language): string {
  const raw = error instanceof Error ? error.message : String(error);
  if (language === "en") return displayTechnicalText(raw);
  if (/failed to fetch|network/i.test(raw)) {
    return "无法连接后端服务，请检查服务状态和端口。";
  }
  if (/not configured|api key/i.test(raw)) {
    return "所选规划器尚未在服务端配置。";
  }
  if (/gpu .*active|gpu .*busy|already has/i.test(raw)) {
    return "所选 GPU 已有活动任务，请选择其他 GPU。";
  }
  if (/already exists|choose a new/i.test(raw)) {
    return "该标识已经存在，请使用新的稳定标识。";
  }
  if (/upload|record|mapping|dataset/i.test(raw)) {
    return "数据校验失败，请检查文件格式、字段映射和数据集设置。";
  }
  if (/hydra|compose|experiment|trainer|model/i.test(raw)) {
    return "配置组合失败，请检查实验、模型、方法和 Hydra 配置。";
  }
  return messages.zh.requestFailed;
}

type MessageKey = keyof typeof messages.en;

interface I18nContextValue {
  language: Language;
  setLanguage: (value: Language) => void;
  toggleLanguage: () => void;
  t: (key: MessageKey) => string;
}

const I18nContext = createContext<I18nContextValue | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [language, setLanguage] = useState<Language>(() => {
    const stored = localStorage.getItem("know-surgery-language");
    return stored === "zh" ? "zh" : "en";
  });
  const update = useCallback((value: Language) => {
    localStorage.setItem("know-surgery-language", value);
    setLanguage(value);
  }, []);
  useEffect(() => {
    document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
  }, [language]);
  const value = useMemo<I18nContextValue>(
    () => ({
      language,
      setLanguage: update,
      toggleLanguage: () => update(language === "en" ? "zh" : "en"),
      t: (key) => messages[language][key]
    }),
    [language, update]
  );
  return (
    <I18nContext.Provider value={value}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n(): I18nContextValue {
  const value = useContext(I18nContext);
  if (!value) {
    throw new Error("useI18n must be used within I18nProvider");
  }
  return value;
}
