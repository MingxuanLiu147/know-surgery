import {
  Check,
  Clipboard,
  FileText,
  Image,
  LoaderCircle,
  TriangleAlert,
  type LucideIcon
} from "lucide-react";
import {
  useEffect,
  useState,
  type ButtonHTMLAttributes,
  type ReactNode
} from "react";
import { useI18n } from "../i18n";
import type { EvidenceLevel, Modality, Operation } from "../types";

export function modalityOperationLabel(operation: Operation, modality: Modality, language: "zh" | "en") {
  const labels = {
    zh: {text: {edit: "文本编辑", unlearning: "文本遗忘", inject: "文本注入"}, multimodal: {edit: "多模态编辑", unlearning: "多模态遗忘", inject: "多模态注入"}},
    en: {text: {edit: "Text Edit", unlearning: "Text Unlearning", inject: "Text Inject"}, multimodal: {edit: "MM Edit", unlearning: "MM Unlearning", inject: "MM Inject"}}
  };
  return labels[language][modality][operation];
}

export function ModalityBadge({modality}: {modality: Modality}) {
  const {language} = useI18n();
  const Icon = modality === "multimodal" ? Image : FileText;
  return <span className={`modality-badge modality-${modality}`}><Icon size={14} aria-hidden="true" />
    {modality === "multimodal" ? (language === "zh" ? "图文多模态" : "Image + Text") : (language === "zh" ? "文本" : "Text")}
  </span>;
}

export function Button({
  children,
  variant = "primary",
  icon: Icon,
  loading = false,
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  icon?: LucideIcon;
  loading?: boolean;
}) {
  return (
    <button
      className={"button button-" + variant + " " + className}
      {...props}
      disabled={loading || props.disabled}
    >
      {loading ? (
        <LoaderCircle size={16} className="spin" aria-hidden="true" />
      ) : Icon ? (
        <Icon size={16} aria-hidden="true" />
      ) : null}
      <span>{children}</span>
    </button>
  );
}

export function IconButton({
  label,
  icon: Icon,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  label: string;
  icon: LucideIcon;
}) {
  return (
    <button
      className="icon-button"
      aria-label={label}
      title={label}
      {...props}
    >
      <Icon size={18} aria-hidden="true" />
    </button>
  );
}

export function StatusBadge({
  level,
  compact = false
}: {
  level: EvidenceLevel | string;
  compact?: boolean;
}) {
  const { t } = useI18n();
  const label =
    level in {
      planned: true,
      configured: true,
      local_validation: true,
      verified_smoke: true,
      verified_result: true
    }
      ? t(level as EvidenceLevel)
      : level.replaceAll("_", " ");
  return (
    <span
      className={"status-badge status-" + level + (compact ? " compact" : "")}
    >
      <span className="status-dot" aria-hidden="true" />
      {label}
    </span>
  );
}

export function OperationBadge({
  operation,
  modality
}: {
  operation: Operation | "evaluation" | "unknown";
  modality?: Modality;
}) {
  const { language, t } = useI18n();
  const label = modality && operation !== "evaluation" && operation !== "unknown"
    ? modalityOperationLabel(operation, modality, language) : t(operation);
  return (
    <span className={"operation-badge operation-" + operation + (modality === "multimodal" ? " operation-multimodal" : "")} title={label}>
      {label}
    </span>
  );
}

export function SectionHeader({
  title,
  action,
  description
}: {
  title: string;
  action?: ReactNode;
  description?: string;
}) {
  return (
    <div className="section-header">
      <div>
        <h2>{title}</h2>
        {description ? (
          <p className="section-description">{description}</p>
        ) : null}
      </div>
      {action ? <div className="section-action">{action}</div> : null}
    </div>
  );
}

export function CopyButton({ text }: { text: string }) {
  const { t, language } = useI18n();
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");
  const copied = copyState === "copied";
  useEffect(() => {
    if (copyState === "idle") return;
    const timer = window.setTimeout(() => setCopyState("idle"), 1600);
    return () => window.clearTimeout(timer);
  }, [copyState]);
  return (
    <IconButton
      label={copied ? t("copied") : copyState === "failed" ? (language === "zh" ? "复制失败，可手动选择路径" : "Copy failed. Select the text to copy it.") : t("copy")}
      icon={copied ? Check : Clipboard}
      onClick={async () => {
        try { await navigator.clipboard.writeText(text); setCopyState("copied"); }
        catch { setCopyState("failed"); }
      }}
    />
  );
}

export function InlineError({ message }: { message: string }) {
  return (
    <div className="inline-message inline-error" role="alert">
      <TriangleAlert size={17} aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}

export function LoadingBlock({ label }: { label: string }) {
  return (
    <div className="loading-block" role="status">
      <LoaderCircle size={20} className="spin" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  icon: Icon,
  title,
  description
}: {
  icon: LucideIcon;
  title: string;
  description?: string;
}) {
  return (
    <div className="empty-state">
      <Icon size={24} aria-hidden="true" />
      <strong>{title}</strong>
      {description ? <span>{description}</span> : null}
    </div>
  );
}
