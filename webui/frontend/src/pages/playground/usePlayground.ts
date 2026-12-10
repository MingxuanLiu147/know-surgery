import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api } from "../../api";
import { useI18n } from "../../i18n";
import type { PlaygroundCheckpoint, PlaygroundRequest, PlaygroundStatus } from "../../types";
import { transcriptMarkdown, type Turn } from "./transcript";
const idle: PlaygroundStatus = {state: "idle", checkpoint_id: null, before_label: null, after_label: null};
export function usePlayground() {
  const {language, t} = useI18n();
  const L = (zh: string, en: string) => language === "zh" ? zh : en;
  const [params, setParams] = useSearchParams();
  const [catalog, setCatalog] = useState<{checkpoints: PlaygroundCheckpoint[]; local_models: Array<{id: string; label: string; path: string}>}>({checkpoints: [], local_models: []});
  const [status, setStatus] = useState<PlaygroundStatus>(idle);
  const [selectedId, setSelectedId] = useState(params.get("checkpoint") || "");
  const [filter, setFilter] = useState("all");
  const [historyQuery, setHistoryQuery] = useState("");
  const [catalogOpen, setCatalogOpen] = useState(true);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [baseOverride, setBaseOverride] = useState("");
  const [loadMode, setLoadMode] = useState<"auto" | "dual" | "swap">("auto");
  const [dtype, setDtype] = useState("auto");
  const [promptMode, setPromptMode] = useState<"chat" | "completion">("chat");
  const [prompt, setPrompt] = useState("");
  const [expected, setExpected] = useState<string>();
  const [systemPrompt, setSystemPrompt] = useState("");
  const [maxTokens, setMaxTokens] = useState(128);
  const [sampling, setSampling] = useState(false);
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.9);
  const [seed, setSeed] = useState(42);
  const [highlight, setHighlight] = useState(true);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [initializing, setInitializing] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [notice, setNotice] = useState("");
  const mounted = useRef(true);
  const generationId = useRef(0);
  const stopRequested = useRef<number | null>(null);
  const generationLock = useRef(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const selected = catalog.checkpoints.find(c => c.id === selectedId);
  const loaded = status.state !== "idle" && status.state !== "error";
  const busy = pending || generating || status.state === "loading" || status.state === "generating";
  const ready = status.state === "ready" && status.checkpoint_id === selectedId;
  const records = catalog.checkpoints.filter(c => filter === "all" || c.operation === filter);
  const featured = records.filter(c => c.tier === "featured");
  const history = records.filter(c => `${c.method} ${c.name} ${c.before_label} ${c.dataset_label || ""}`.toLowerCase().includes(historyQuery.trim().toLowerCase()));
  const verificationSummary = selected?.verification_summary;
  const observation = typeof verificationSummary === "string" ? verificationSummary : verificationSummary?.[language];

  function chooseCheckpoint(id: string) {
    setSelectedId(id); setTurns([]); setNotice(""); setError("");
    setParams(id ? {checkpoint: id} : {}, {replace: true});
  }

  useEffect(() => {
    mounted.current = true;
    Promise.all([api.playgroundCheckpoints(), api.playgroundStatus()]).then(([value, current]) => {
      if (!mounted.current) return;
      setCatalog(value); setStatus(current);
      setSelectedId(previous => current.checkpoint_id || (value.checkpoints.some(c => c.id === previous) ? previous : "") || value.checkpoints.find(c => c.tier === "featured" && c.verified_diff)?.id || value.checkpoints.find(c => c.tier === "featured")?.id || value.checkpoints[0]?.id || "");
      if (current.checkpoint_id) setCatalogOpen(false);
    }).catch(caught => { if (mounted.current) setError(String(caught.message || caught)); }).finally(() => { if (mounted.current) setInitializing(false); });
    return () => { mounted.current = false; generationId.current += 1; };
  }, []);

  useEffect(() => {
    setPromptMode(selected?.default_prompt_mode || "chat");
    setSystemPrompt(selected?.default_system_prompt || "");
    setMaxTokens(selected?.default_max_new_tokens || 128);
    setBaseOverride(""); setExpected(undefined); setPrompt("");
  }, [selectedId, selected?.default_prompt_mode, selected?.default_system_prompt, selected?.default_max_new_tokens]);

  useEffect(() => {
    if (selected && selected.tier !== "featured") setHistoryOpen(true);
  }, [selectedId, selected?.tier]);

  useEffect(() => {
    if (!["loading", "generating"].includes(status.state)) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try { const value = await api.playgroundStatus(); if (!cancelled) setStatus(value); }
      catch (caught) { if (!cancelled) setError(String((caught as Error).message)); }
      if (!cancelled) timer = setTimeout(poll, 1200);
    };
    timer = setTimeout(poll, 700);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [status.state]);

  async function load() {
    if (!selected || pending) return;
    setPending(true); setError(""); setNotice("");
    try {
      const value = await api.playgroundLoad({checkpoint_id: selected.id, before_model_override: baseOverride || null, load_mode: loadMode, dtype});
      if (mounted.current) { setStatus(value); setTurns([]); setCatalogOpen(false); setParams({checkpoint: selected.id}, {replace: true}); }
    } catch (caught) { if (mounted.current) setError(String((caught as Error).message || caught)); }
    finally { if (mounted.current) setPending(false); }
  }
  async function unload(browse = false) {
    generationId.current += 1;
    generationLock.current = false;
    setPending(true); setError("");
    try { const value = await api.playgroundUnload(); if (mounted.current) { setStatus(value); setNotice("unloaded"); setCatalogOpen(browse); } return true; }
    catch (caught) { if (mounted.current) setError(String((caught as Error).message || caught)); return false; }
    finally { if (mounted.current) { setPending(false); setGenerating(false); setStopping(false); } }
  }
  async function selectCheckpoint(id: string) {
    if (busy || id === selectedId) return;
    if (loaded && (!ready || !await unload(true))) return;
    chooseCheckpoint(id);
  }
  async function generate(regenerate?: number) {
    if (!ready || busy || generationLock.current || (!prompt.trim() && regenerate === undefined)) return;
    generationLock.current = true;
    const prior = regenerate === undefined ? null : turns[regenerate];
    const messages: PlaygroundRequest["messages"] = [];
    // One shared transcript avoids confounding model differences with different histories.
    if (promptMode === "chat") for (const turn of turns) {
      messages.push({role: "user", content: turn.prompt});
      if (turn.result.before.text) messages.push({role: "assistant", content: turn.result.before.text});
    }
    messages.push({role: "user", content: prompt.trim()});
    const request = prior?.request || {messages, prompt_mode: promptMode, system_prompt: systemPrompt, max_new_tokens: maxTokens, do_sample: sampling, temperature, top_p: topP, seed};
    const current = ++generationId.current;
    setGenerating(true); setError(""); setStatus(s => ({...s, state: "generating"}));
    try {
      const result = await api.playgroundGenerate(request);
      if (!mounted.current || current !== generationId.current) return;
      if (stopRequested.current === current && result.before.finish_reason !== "stopped" && result.after.finish_reason !== "stopped") return;
      const turn: Turn = {prompt: prior?.prompt || prompt.trim(), expected: prior?.expected || expected, request, result, source: prior?.source || {checkpoint: selected!.relative_path, before: status.before_label || selected!.before_label, after: selected!.name, method: selected!.method}};
      setTurns(previous => regenerate === undefined ? [...previous, turn] : [...previous.slice(0, regenerate), turn]);
      if (regenerate === undefined) { setPrompt(""); setExpected(undefined); }
    } catch (caught) { if (mounted.current && current === generationId.current) setError(String((caught as Error).message || caught)); }
    finally {
      if (mounted.current && current === generationId.current) {
        generationLock.current = false;
        setGenerating(false); setStopping(false);
        try {
          const latest = await api.playgroundStatus();
          if (mounted.current && current === generationId.current) setStatus(latest);
        } catch {
          if (mounted.current && current === generationId.current) setStatus(s => ({...s, state: "error"}));
        }
      }
    }
  }
  async function stop() {
    const current = generationId.current;
    stopRequested.current = current;
    setStopping(true);
    try {
      await api.playgroundStop();
    } catch (caught) {
      if (mounted.current && current === generationId.current) {
        stopRequested.current = null;
        setError(String((caught as Error).message || caught));
        setStopping(false);
      }
    }
  }
  function exportMarkdown() {
    const text = transcriptMarkdown(turns, language);
    const url = URL.createObjectURL(new Blob([text], {type: "text/markdown;charset=utf-8"}));
    const anchor = document.createElement("a"); anchor.href = url; anchor.download = "know-surgery-model-compare.md"; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  const stateLabels = {idle: L("未加载", "Idle"), loading: L("加载中", "Loading"), ready: L("已就绪", "Ready"), generating: L("生成中", "Generating"), error: L("加载失败", "Error")};
  const modeLabels: Record<string, string> = {auto: L("自动", "Auto"), dual: L("双模型驻留", "Dual models"), swap: L("顺序切换", "Sequential swap"), shared_base_peft: L("共享基座 · PEFT", "Shared base · PEFT"), shared_base_loreft: L("共享基座 · LoReFT", "Shared base · LoReFT")};
  const artifactLabels = {full_model: L("完整权重", "Full model"), peft_adapter: "PEFT", loreft_intervention: "LoReFT", edit_artifact: L("编辑状态", "Edit artifact")};
  const probeLabels = {target: L("目标", "Target"), paraphrase: L("改写", "Paraphrase"), locality: L("局部性", "Locality"), forget: L("遗忘", "Forget"), retain: L("保留", "Retain")};

  return {
    language, t, L, catalog, status, selectedId, filter, setFilter, historyQuery, setHistoryQuery,
    catalogOpen, setCatalogOpen, historyOpen, setHistoryOpen, baseOverride, setBaseOverride,
    loadMode, setLoadMode, dtype, setDtype, promptMode, setPromptMode, prompt, setPrompt, expected,
    setExpected, systemPrompt, setSystemPrompt, maxTokens, setMaxTokens, sampling, setSampling,
    temperature, setTemperature, topP, setTopP, seed, setSeed, highlight, setHighlight, turns,
    setTurns, error, pending, initializing, generating, stopping, notice, input, selected, loaded,
    busy, ready, records, featured, history, observation, selectCheckpoint, load, unload, generate,
    stop, exportMarkdown, stateLabels, modeLabels, artifactLabels, probeLabels
  };
}
