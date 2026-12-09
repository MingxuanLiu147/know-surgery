import { Info, Scale } from "lucide-react";
import { displayTechnicalText, useI18n } from "../i18n";
import { RunComparisonViews } from "./RunComparisonViews";
import type { RunComparisonData } from "../data/run-comparison";

const warningLabels: Record<string, string> = {
  comparison_settings_incomplete_or_different: "请检查各运行是否完成评测、具有相同效果指标，并采用一致的比较条件。",
  metric_protocol_or_scoring_mismatch: "部分指标的评测协议或评分方式未记录，或各运行采用的方式不同。"
};

const legacyCodes: Record<string, string> = {
  "Check that both runs have completed evaluation, share quality metrics, and use matching comparison settings.": "comparison_settings_incomplete_or_different",
  "Metric protocols or scoring semantics are missing or different.": "metric_protocol_or_scoring_mismatch"
};

const legacyBasis: Record<string, string> = {
  "Compares recorded inputs, model revision, record counts, evaluation settings, run limits and environment.": "按已记录的输入、模型版本、样本数、评测设置、运行设置和环境比较。",
  "Compares recorded inputs, model revision, record counts, evaluation settings, run limits, environment, metric protocols and scoring semantics. Unmatched results remain side by side without a ranking.": "按已记录的输入、模型版本、样本数、评测与运行设置、环境、指标协议和评分方式比较。条件不匹配的结果仅并列展示，不作排名。"
};

export function ComparisonFairness({comparison}: {comparison: RunComparisonData}) {
  const { language, t } = useI18n();
  const fairnessLabels: Record<string, string> = {
    operation: t("fairnessOperation"),
    model: t("fairnessModel"),
    dataset: t("fairnessDataset"),
    scope: t("fairnessScope"),
    evidence_level: language === "zh" ? "结果状态" : "Result status",
    model_revision: language === "zh" ? "模型版本" : "Model revision",
    request_count: language === "zh" ? "样本数" : "Sample count",
    protocol: language === "zh" ? "评测协议" : "Evaluation protocol",
    evaluation: language === "zh" ? "评测设置" : "Evaluation settings",
    budget: language === "zh" ? "运行设置" : "Run settings",
    seed: language === "zh" ? "随机种子" : "Seed",
    environment: language === "zh" ? "运行环境" : "Environment",
    complete_benchmark: language === "zh" ? "评测完成情况" : "Evaluation completion"
  };
  const conditionValue = (value: unknown): string => {
    if (value === null || value === undefined || value === "") return language === "zh" ? "未记录" : "Not recorded";
    if (typeof value === "boolean") return language === "zh" ? (value ? "是" : "否") : (value ? "Yes" : "No");
    return displayTechnicalText(typeof value === "string" ? value : JSON.stringify(value));
  };
  const conditions = [
    ...Object.entries(comparison.fairness),
    ...Object.entries(comparison.metric_alignment || {}).map(([id, item]) => [
      id, { ...item, values: item.values || comparison.results.map(result => {
        const metric = result.metrics.find(candidate => candidate.id === id);
        return metric && { protocol_version: metric.protocol_version, scoring: metric.scoring,
          measurement_kind: metric.measurement_kind, unit: metric.unit };
      }) }
    ] as const)
  ];
  const unmatchedConditions = conditions.filter(([, item]) => !item.known || !item.equal);
  const firstMismatch = unmatchedConditions[0];
  return <>
    <div
      className={
        "fairness-banner " +
        (comparison.comparable ? "is-comparable" : "is-exploratory")
      }
    >
      {comparison.comparable ? (
        <Scale size={20} />
      ) : (
        <Info size={20} />
      )}
      <div>
        <strong>
          {comparison.comparable
            ? t("comparable")
            : t("exploratory")}
        </strong>
        <span>
          {comparison.comparable
            ? t("fairnessMatch")
            : t("fairnessMismatch")}
        </span>
        {firstMismatch && <p className="first-mismatch">
          <strong>{language === "zh" ? "首项差异" : "First mismatch"} · {fairnessLabels[firstMismatch[0]] || firstMismatch[0]}</strong>
          {firstMismatch[1].values.map((value, i) => <span key={comparison.results[i]?.id || i}>{comparison.results[i]?.name} · {conditionValue(value)}</span>)}
        </p>}
      </div>
    </div>

    <RunComparisonViews key={comparison.results.map(result => result.id).join(":")} comparison={comparison} />

    <details className="source-details comparison-conditions">
      <summary>{language === "zh" ? "查看比较条件" : "View comparison conditions"} · {unmatchedConditions.length
        ? (language === "zh" ? `${unmatchedConditions.length} 项缺失或不同` : `${unmatchedConditions.length} missing or different`)
        : (language === "zh" ? "已记录条件一致" : "Recorded conditions match")}</summary>
    {comparison.comparison_basis ? <p className="section-description">{language === "zh" && legacyBasis[comparison.comparison_basis] || comparison.comparison_basis}</p> : null}
    {comparison.warnings.length ? <div className="comparison-notes" role="note">
      {comparison.warnings.map((warning, index) => <p key={index}>{language === "zh" && warningLabels[comparison.warning_codes?.[index] ?? legacyCodes[warning]] || warning}</p>)}
    </div> : null}
      <div className="fairness-grid">
      {conditions.map(([key, item]) => (
        <div
          className={
            "fairness-cell " +
            (item.known && item.equal ? "passes" : "fails")
          }
          key={key}
        >
          <span>{fairnessLabels[key] || key.replaceAll("_", " ")}</span>
          <strong>
            {item.known
              ? item.equal
                ? t("match")
                : t("differs")
              : (language === "zh" ? "未记录" : "Not recorded")}
          </strong>
          <details className="source-details">
            <summary>{language === "zh" ? "查看各运行" : "View runs"}</summary>
            {item.values.map((value, index) => <p key={index}>
              <b>{displayTechnicalText(comparison.results[index]?.name || String(index + 1))}</b>: {conditionValue(value)}
            </p>)}
          </details>
        </div>
      ))}
      </div>
    </details>

  </>;
}
