import { useState } from "react";
import { api } from "../api";
import type { ProviderInfo, ProviderProbe } from "../types";
import { Button } from "./ui";
import examples from "./provider-examples.md?raw";

const errorsZh: Record<string, string> = {
  "Provider is not configured on the server.": "服务端尚未配置此模型",
  "Provider connection timed out.": "连接超时",
  "Could not reach the provider.": "无法连接到模型服务",
  "Invalid provider endpoint configuration.": "端点地址配置无效",
  "Invalid provider configuration or response.": "服务配置或响应格式无效",
  "Provider returned an empty reply.": "模型返回了空回复",
  "Provider response is too large.": "模型响应过大"
};

function probeMessage(error: string | null, zh: boolean) {
  if (!zh || !error) return error;
  return errorsZh[error] ?? error.replace(/^Provider returned HTTP (\d+)\.$/, "模型服务返回 HTTP $1");
}

function ProviderRow({ info, zh }: { info: ProviderInfo; zh: boolean }) {
  const [pending, setPending] = useState(false);
  const [probe, setProbe] = useState<ProviderProbe | null>(null);
  async function test() {
    setPending(true);
    setProbe(null);
    try { setProbe(await api.testProvider(info.id)); }
    catch { setProbe({ provider: info.id, model: info.model ?? null, ok: false, latency_ms: null,
      error: zh ? "无法访问工作台服务" : "Workbench service unreachable" }); }
    finally { setPending(false); }
  }
  return <li className="provider-row">
    <div><strong>{info.label}</strong><span className={info.configured ? "provider-ready" : ""}>{info.configured ? (zh ? "已配置" : "Configured") : (zh ? "未配置" : "Unconfigured")}</span>
      <small>{[info.model, info.base_url_host].filter(Boolean).join(" · ")}</small></div>
    <Button variant="secondary" loading={pending} disabled={pending} onClick={() => void test()}>{zh ? "测试连接" : "Test connection"}</Button>
    <output aria-live="polite">{pending ? (zh ? "连接中…" : "Connecting…") : probe ? [
      probe.ok ? (zh ? "连接成功" : "Connected") : probeMessage(probe.error, zh),
      probe.latency_ms != null ? probe.latency_ms + " ms" : null
    ].filter(Boolean).join(" · ") : ""}</output>
  </li>;
}

export function ProviderSettings({ providers, language, tools, external }: {
  providers: ProviderInfo[]; language: "en" | "zh"; tools: { all: number; bound: number } | null; external: number;
}) {
  const zh = language === "zh";
  return <details className="provider-settings">
    <summary>{zh ? "大模型接入与测试" : "Model connections"}</summary>
    <ul>{providers.map(info => <ProviderRow key={info.id} info={info} zh={zh} />)}</ul>
    <details><summary>{zh ? "服务端配置示例" : "Server configuration examples"}</summary>
      <p>{zh ? "在服务端环境文件中填写相应变量，重启服务后测试。无鉴权的本地端点可留空密钥。" : "Set the relevant variables in the server environment file, restart the service, then test. A local endpoint can use an empty key."}</p>
      <code>~/.config/know-surgery/webui.env</code><pre>{examples.trim()}</pre>
    </details>
    <p>{tools && (zh
      ? `内置 Agent 可调用 ${tools.all} 个 Skill（含恢复运行）。绑定当前配置后可用 ${tools.bound} 个检查、报告与恢复工具，以及预览和执行工具。`
      : `The agent can call ${tools.all} Skills including run recovery. A session bound to this configuration has ${tools.bound} inspection, reporting and recovery tools plus preview and execution. `)}
      <code>preview_configuration</code> / <code>run_configuration</code>
      {zh ? " 通过预检与已审核配置哈希保护执行。" : " use preflight and the reviewed configuration hash to protect execution."}</p>
    <p>{zh ? "外部 Codex 或 Claude Code 通过 " : "For Codex or Claude Code, use "}<code>know-surgery export-skills</code>
      {zh ? ` 获取${external ? external + " 份" : ""}工作流，包括模型与数据集扩展。` : ` to export ${external ? external + " " : ""}workflows, including model and dataset extensions.`}</p>
  </details>;
}
