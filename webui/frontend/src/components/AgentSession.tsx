import { CheckCircle2, ChevronDown, Circle, LoaderCircle, XCircle } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { ComposePayload, Modality } from "../types";
import { displayTechnicalText, localizedSkillName, uiErrorMessage } from "../i18n";
import { useDraftField } from "../state/TaskDraft";
import { Button, CopyButton, InlineError } from "./ui";

export function AgentSession({ intent, provider, language, modality, configuration, previewHash, previewValid, reviewedConfigHash }: {
  intent: string; provider: string; language: "en" | "zh"; modality?: Modality;
  configuration: ComposePayload; previewHash?: string; previewValid: boolean;
  reviewedConfigHash?: string;
}) {
  const zh = language === "zh";
  const [execute, setExecute] = useState(false);
  const [trace, setTrace] = useDraftField("agentTrace");
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const startLock = useRef(false);
  const active = !!trace && ["pending", "running", "cancelling"].includes(trace.status);
  const configurationKey = JSON.stringify(configuration);

  async function call(path: string, payload?: object) {
    const response = await fetch("/api/v1/agent/sessions" + path, payload ? {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    } : undefined);
    const value = await response.json();
    if (!response.ok) throw new Error(typeof value.detail === "string" ? value.detail : JSON.stringify(value.detail));
    return value;
  }

  useEffect(() => { setExecute(false); }, [configurationKey, reviewedConfigHash]);
  useEffect(() => {
    if (!active || !trace) return;
    let disposed = false;
    let timer: number;
    const poll = async () => {
      try {
        const value = await call("/" + trace.session_id);
        if (!disposed) { setTrace(value); setError(""); }
      } catch (err) {
        if (!disposed) setError(uiErrorMessage(err, language));
      } finally {
        if (!disposed) timer = window.setTimeout(poll, 1500);
      }
    };
    void poll();
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [active, trace?.session_id]);

  async function start() {
    if (startLock.current || active || (execute && (!previewValid || !reviewedConfigHash))) return;
    startLock.current = true;
    setStarting(true); setError("");
    try {
      const result = await call("", { intent, provider, modality, configuration,
        preview_hash: previewHash, reviewed_config_hash: reviewedConfigHash, execute, max_steps: 12, timeout: 600 });
      setTrace({ ...result, calls: [] });
    } catch (err) { setError(uiErrorMessage(err, language)); }
    finally { startLock.current = false; setStarting(false); }
  }

  const statusLabels: Record<string, string> = zh ? {
    pending: "等待开始", running: "执行中", cancelling: "正在停止", cancelled: "已停止",
    completed: "已完成", succeeded: "已完成", failed: "失败", stopped: "已停止"
  } : { pending: "Pending", running: "Running", cancelling: "Stopping", cancelled: "Stopped",
    completed: "Completed", succeeded: "Completed", failed: "Failed", stopped: "Stopped" };

  return <section className="agent-plan autonomous-agent" aria-label={zh ? "Agent 执行" : "Agent execution"}>
    <h3>{zh ? "使用 Agent 执行当前任务" : "Use Agent for this task"}</h3>
    <p>{zh ? "Agent 使用当前任务的配置，按运行结果选择下一步技能。" :
      "The Agent uses this task’s configuration and chooses the next Skill from observed results."}</p>
    <label className="agent-execute-option"><input type="checkbox" checked={execute} disabled={active || !previewValid || !reviewedConfigHash}
      onChange={event => setExecute(event.target.checked)} />
      {zh ? "执行已预览的配置" : "Execute the previewed configuration"}</label>
    {(!previewValid || !reviewedConfigHash) && <p className="muted">{zh ? "预览并确认层数、参数和数据后可启用执行。" : "Preview and confirm the layers, parameters and data to enable execution."}</p>}
    <div className="agent-actions">
      <Button variant="secondary" disabled={active || provider === "local" || intent.trim().length < 3}
        loading={starting} onClick={start}>{execute ? (zh ? "启动 Agent" : "Start Agent") : (zh ? "Agent 预览" : "Agent preview")}</Button>
      {active && <Button variant="secondary" onClick={() => {
        call("/" + trace!.session_id + "/stop", {}).then(() => setTrace(old => old && ({ ...old, status: "cancelling" })))
          .catch(err => setError(uiErrorMessage(err, language)));
      }}>{zh ? "停止" : "Stop"}</Button>}
    </div>
    {provider === "local" && <p>{zh ? "选择已在服务端配置的 OpenAI 或 DeepSeek。" : "Select a server-configured OpenAI or DeepSeek provider."}</p>}
    {error && <InlineError message={error} />}
    {trace && <div className="agent-trace" aria-live="polite">
      <div className="trace-heading"><strong className={`trace-status trace-${trace.status}`}>{statusLabels[trace.status] || trace.status}</strong><span>{trace.calls.length} {zh ? "步执行记录" : "steps recorded"}</span></div>
      <div className="agent-timeline">{trace.calls.map((item, index) => <AgentStep key={`${trace.session_id}-${index}`} item={item} index={index} language={language}
        defaultOpen={item.status === "failed" || !!item.error || (item.status === "running" && index === trace.calls.length - 1)} statusLabel={statusLabels[item.status] || item.status} />)}</div>
      {(trace.response || trace.error) && <p>{trace.response || trace.error}</p>}
      <div className="agent-actions">
        {trace.run_id && <Link to={"/runs?selected=" + encodeURIComponent(trace.run_id)}>{zh ? "查看运行与结果" : "View run and results"}</Link>}
        <a href={"/api/v1/agent/sessions/" + trace.session_id} target="_blank" rel="noreferrer">
          {zh ? "打开执行记录" : "Open execution trace"}</a>
      </div>
    </div>}
  </section>;
}

function AgentStep({ item, index, language, defaultOpen, statusLabel }: {
  item: { skill: string; status: string; command?: string; error?: string; output?: string }; index: number;
  language: "en" | "zh"; defaultOpen: boolean; statusLabel: string;
}) {
  const [expanded, setExpanded] = useState<boolean | null>(null);
  const open = expanded ?? defaultOpen;
  const failed = item.status === "failed" || !!item.error;
  const Icon = failed ? XCircle : ["succeeded", "completed"].includes(item.status) ? CheckCircle2 : item.status === "running" ? LoaderCircle : Circle;
  return <article className={`agent-step trace-${failed ? "failed" : item.status}`}>
    <button type="button" className="agent-step-toggle" aria-expanded={open} onClick={() => setExpanded(!open)}>
      <span className="agent-step-index">{String(index + 1).padStart(2, "0")}</span>
      <span className="agent-step-name"><strong>{localizedSkillName(item.skill, language)}</strong><small>{displayTechnicalText(item.skill)}</small></span>
      <span className="trace-status"><Icon size={15} className={item.status === "running" ? "spin" : ""} />{statusLabel}</span><ChevronDown size={16} className={open ? "is-open" : ""} />
    </button>
    {open && <div className="agent-step-body">
      {item.command && <div className="agent-command"><CopyButton text={item.command} /><pre><code>{item.command}</code></pre></div>}
      {item.output && <pre className="agent-output">{item.output}</pre>}
      {item.error && <div className="agent-step-error" role="alert">{item.error}</div>}
    </div>}
  </article>;
}
