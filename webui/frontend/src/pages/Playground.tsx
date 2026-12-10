import { ArrowRight, Check, Download, LoaderCircle, MessagesSquare, Play, RotateCcw, Search, Send, Square, Trash2, Unplug } from "lucide-react";
import { Button, CopyButton, InlineError, OperationBadge } from "../components/ui";
import { TextDiff } from "../components/TextDiff";
import { turnMarkdown } from "./playground/transcript";
import { usePlayground } from "./playground/usePlayground";
import { uiErrorMessage } from "../i18n";
function methodLabel(value: string) {
  return value === "InjectTrainer" ? "Full FT" : value.replace(/(?:Merge)?Editor$/, "").replace(/Trainer$/, "");
}

function playgroundError(error: unknown, language: "en" | "zh") {
  const raw = error instanceof Error ? error.message : String(error);
  const boundary = raw.lastIndexOf(" / ");
  if (boundary >= 0) return language === "zh" ? raw.slice(boundary + 3) : raw.slice(0, boundary);
  return uiErrorMessage(error, language);
}

export function Playground() {
  const {
    language, t, L, catalog, status, selectedId, filter, setFilter, historyQuery, setHistoryQuery,
    catalogOpen, setCatalogOpen, historyOpen, setHistoryOpen, baseOverride, setBaseOverride,
    loadMode, setLoadMode, dtype, setDtype, promptMode, setPromptMode, prompt, setPrompt,
    setExpected, systemPrompt, setSystemPrompt, maxTokens, setMaxTokens, sampling, setSampling,
    temperature, setTemperature, topP, setTopP, seed, setSeed, highlight, setHighlight, turns,
    setTurns, error, pending, initializing, generating, stopping, notice, input, selected, loaded,
    busy, ready, records, featured, history, observation, selectCheckpoint, load, unload, generate,
    stop, exportMarkdown, stateLabels, modeLabels, artifactLabels, probeLabels
  } = usePlayground();
  return <div className="page playground-page">
    <header className="page-heading"><div><h1>{t("modelCompare")}</h1><p>{L("同一道问题，查看知识更新前后的真实回答。", "One prompt. Compare live responses before and after a knowledge update.")}</p></div></header>
    {error || status.error ? <InlineError message={playgroundError(new Error(error || status.error || ""), language)} /> : null}
    <section className="panel playground-setup" aria-label={L("选择与加载模型", "Select and load models")}>
      {(ready || status.state === "generating") && !catalogOpen && selected ? <div className="active-checkpoint">
        <strong title={selected.name}>{methodLabel(selected.method)} · {selected.before_label}</strong>
        <span role="status" className="model-state" data-state={status.state}>{stateLabels[status.state]}</span>
        <Button variant="secondary" disabled={busy} onClick={() => setCatalogOpen(true)}>{L("切换模型", "Switch model")}</Button>
        <Button variant="ghost" icon={Unplug} disabled={busy} onClick={() => void unload()}>{L("卸载模型", "Unload")}</Button>
      </div> : <>
      <details className="playground-catalog" open={catalogOpen} onToggle={event => setCatalogOpen(event.currentTarget.open)}>
        <summary><strong>{L("精选模型产物", "Featured checkpoints")}</strong><span>{catalog.checkpoints.filter(c => c.tier === "featured").length} {L("项", "available")}</span></summary>
        <div className="playground-filter" role="group" aria-label={L("操作筛选", "Operation filter")}>
          {["all", "unlearning", "inject", "edit"].map(value => <button key={value} className={filter === value ? "active" : ""} aria-pressed={filter === value} disabled={busy} onClick={() => {
            setFilter(value);
            const choices = catalog.checkpoints.filter(c => value === "all" || c.operation === value);
            if (!loaded && !choices.some(c => c.id === selectedId)) void selectCheckpoint(choices.find(c => c.tier === "featured" && c.verified_diff)?.id || choices.find(c => c.tier === "featured")?.id || choices[0]?.id || "");
          }}>{value === "all" ? L("全部", "All") : value === "unlearning" ? L("遗忘", "Unlearning") : value === "inject" ? L("注入", "Injection") : L("编辑", "Editing")} <span>{catalog.checkpoints.filter(record => record.tier === "featured" && (value === "all" || record.operation === value)).length}</span></button>)}
        </div>
        {initializing ? <p className="muted" role="status">{L("正在读取产物…", "Reading checkpoints…")}</p> : <div className="checkpoint-cards" aria-label={L("精选模型", "Featured models")}>
          {featured.map(record => <button type="button" className="checkpoint-card" data-operation={record.operation} key={record.id}
            aria-pressed={selectedId === record.id} disabled={busy} onClick={() => void selectCheckpoint(record.id)}>
            <span className="checkpoint-card-head"><strong>{methodLabel(record.method)}</strong><OperationBadge operation={record.operation} /></span>
            <span className="checkpoint-base">{record.before_label}</span>
            <span className="checkpoint-data">{record.dataset_label || L("已保存任务", "Saved task")}</span>
            <span className="checkpoint-card-foot"><span>{artifactLabels[record.artifact_type]} · {record.sample_prompts.length} {L("探针", "probes")}</span>
              {record.verified_diff && <span className="checkpoint-verified"><Check size={13} aria-hidden="true" />{L("已实测", "Verified diff")}</span>}
            </span>
          </button>)}
        </div>}
        {!initializing && !featured.length && <p className="muted">{L("此类操作暂无精选产物，可查看历史记录。", "No featured checkpoint for this operation. Browse saved history below.")}</p>}
        <details className="checkpoint-history" open={historyOpen} onToggle={event => setHistoryOpen(event.currentTarget.open)}>
          <summary>{L("查看全部历史产物", "Browse all saved checkpoints")} <span>({catalog.checkpoints.length})</span></summary>
          <div className="checkpoint-history-fields">
            <label className="search-field"><Search size={16} aria-hidden="true" /><input type="search" aria-label={L("搜索产物", "Search checkpoints")} placeholder={L("搜索方法、模型、数据集", "Search method, model or dataset")} value={historyQuery} onChange={event => setHistoryQuery(event.target.value)} disabled={busy} /></label>
            <label className="field playground-artifact"><span>{L("历史产物", "Saved checkpoint")}</span><select value={selectedId} disabled={busy || initializing} onChange={e => void selectCheckpoint(e.target.value)}><option value="">{L("选择已保存的模型", "Select saved weights")}</option>{selected && !history.some(record => record.id === selected.id) && <option value={selected.id}>{methodLabel(selected.method)} · {selected.name}</option>}{history.map(record => <option value={record.id} key={record.id}>{methodLabel(record.method)} · {record.before_label} · {record.name}</option>)}</select></label>
          </div>
        </details>
      </details>
      <div className="playground-selection-heading"><h2>{selected ? `${methodLabel(selected.method)} · ${selected.dataset_label || L("已保存任务", "Saved task")}` : L("选择一次知识更新", "Select a knowledge update")}</h2>
        <div className="playground-lifecycle"><Button icon={Play} onClick={() => void load()} loading={pending || status.state === "loading"} disabled={loaded || !selected || (!selected.before_available && !baseOverride)}>{status.state === "loading" ? L("加载中", "Loading") : L("加载模型", "Load Models")}</Button><Button variant="secondary" icon={Unplug} onClick={() => void unload()} disabled={pending || status.state === "idle"}>{L("卸载模型", "Unload")}</Button></div>
      </div>
      {selected?.verified_diff && observation && <p className="checkpoint-observation"><Check size={15} aria-hidden="true" />{observation}</p>}
      {selected && <><div className="playground-pair"><div><small>{L("手术前 · 原始模型", "Before · Original model")}</small>{selected.before_available ? <strong>{selected.before_label}</strong> : <label className="field"><span>{L("原始本地基座", "Original local base")}</span><select value={baseOverride} onChange={e => setBaseOverride(e.target.value)} disabled={loaded || pending}><option value="">{L("选择原始模型", "Select original model")}</option>{catalog.local_models.map(m => <option key={m.id} value={m.id}>{m.label}</option>)}</select></label>}</div><ArrowRight size={19} aria-hidden="true" /><div><small>{L("手术后", "After surgery")}</small><strong>{selected.name}</strong><span>{methodLabel(selected.method)} · {artifactLabels[selected.artifact_type]}</span></div><OperationBadge operation={selected.operation} /></div>
        <div className="playground-status-row"><span className={"playground-status state-" + status.state} role="status">{["loading", "generating"].includes(status.state) ? <LoaderCircle size={14} className="spin" /> : <span className="status-dot" />}{stateLabels[status.state]}</span>{loaded && <span>{modeLabels[status.load_mode || "auto"] || status.load_mode}</span>}<span className="playground-saved-date">{L("保存于", "Saved")} {new Date(selected.updated_at).toLocaleDateString(language === "zh" ? "zh-CN" : "en-US")}</span><span aria-live="polite">{notice === "unloaded" ? L("模型已卸载", "Models unloaded") : ""}</span></div>
        <details className="playground-load-options"><summary>{L("加载设置", "Load settings")}</summary><div className="playground-controls"><label className="field"><span>{L("加载方式", "Load strategy")}</span><select value={loadMode} disabled={loaded || pending} onChange={e => setLoadMode(e.target.value as typeof loadMode)}>{["auto", "dual", "swap"].map(m => <option key={m} value={m}>{modeLabels[m]}</option>)}</select></label><label className="field"><span>{L("精度", "Precision")}</span><select value={dtype} disabled={loaded || pending} onChange={e => setDtype(e.target.value)}>{["auto", "float32", "bfloat16", "float16"].map(value => <option key={value} value={value}>{value === "auto" ? L("保存时的精度", "Saved precision") : value}</option>)}</select></label></div></details>
      </>}
      {!initializing && !records.length && <p className="muted">{L("此类操作尚未发现保存的模型权重。", "No saved model weights found for this operation.")}</p>}
      </>}
    </section>
    <section className="playground-decoding panel"><div className="playground-prompt-modes" role="group" aria-label={L("提示模式", "Prompt mode")}><button aria-pressed={promptMode === "chat"} disabled={busy} onClick={() => setPromptMode("chat")}>{L("对话", "Chat")}</button><button aria-pressed={promptMode === "completion"} disabled={busy} onClick={() => setPromptMode("completion")}>{L("原始续写", "Raw completion")}</button><span>{promptMode === "chat" ? L("两侧共用原始模型的回答作为对话历史。", "Both sides share the original model’s replies as conversation history.") : L("直接补全文本，不添加对话模板。", "Complete the raw text without a chat template.")}</span></div>
      <details><summary>{L("生成参数", "Decoding settings")} <span className="muted">· {sampling ? L("采样", "Sampling") : L("确定性生成", "Greedy")} · {maxTokens} tokens · seed {seed}</span></summary><div className="playground-controls"><label className="checkbox-field"><input type="checkbox" checked={sampling} disabled={busy} onChange={e => setSampling(e.target.checked)} />{L("采样", "Sampling")}</label>{([{label: L("最大输出", "Max new tokens"), value: maxTokens, change: setMaxTokens, min: 16, max: 512, step: 1, disabled: busy}, {label: L("温度", "Temperature"), value: temperature, change: setTemperature, min: 0.01, max: 1.5, step: 0.1, disabled: busy || !sampling}, {label: "Top-p", value: topP, change: setTopP, min: 0.1, max: 1, step: 0.1, disabled: busy || !sampling}, {label: L("随机种子", "Seed"), value: seed, change: setSeed, min: 0, max: 2147483647, step: 1, disabled: busy}]).map(setting => <label className="field" key={setting.label}><span>{setting.label}</span><input type="number" min={setting.min} max={setting.max} step={setting.step} value={setting.value} disabled={setting.disabled} onChange={e => setting.change(Number(e.target.value))} /></label>)}</div>{promptMode === "chat" && <label className="field"><span>{L("系统提示（可选）", "System prompt (optional)")}</span><textarea value={systemPrompt} rows={2} maxLength={4000} disabled={busy} onChange={e => setSystemPrompt(e.target.value)} /></label>}</details>
    </section>
    <section className="playground-arena" aria-label={L("手术前后回答", "Before and after responses")}>
      <div className="playground-toolbar"><label className="checkbox-field"><input type="checkbox" checked={highlight} onChange={e => setHighlight(e.target.checked)} />{L("差异高亮", "Highlight diff")}</label><div><Button variant="ghost" icon={Download} disabled={!turns.length} onClick={exportMarkdown}>{L("导出 Markdown", "Export Markdown")}</Button><Button variant="ghost" icon={Trash2} disabled={!turns.length || busy} onClick={() => setTurns([])}>{L("清空对话", "Clear")}</Button></div></div>
      {!!selected?.sample_prompts.length && <div className="playground-probes">{selected.sample_prompts.map((probe, i) => <button key={i} disabled={busy} title={probe.prompt} onClick={() => {setPrompt(probe.prompt); setExpected(probe.expected); input.current?.focus();}}><span>{probeLabels[probe.category]}</span>{probe.prompt}</button>)}</div>}
      {!turns.length && <div className="playground-empty"><MessagesSquare size={32} /><h2>{ready ? L("输入问题，比较真实输出", "Ask a question, compare live outputs") : L("从一次知识更新开始", "Start with a knowledge update")}</h2><p>{L("选择保存的产物 → 加载模型 → 输入问题或选择探针。", "Select a checkpoint → Load models → Ask a question or select a saved probe.")}</p></div>}
      <div className="playground-turns" aria-live="polite">{turns.map((turn, index) => <article className="playground-turn" data-operation={selected?.operation} key={index}><div className="playground-question"><div><strong>{turn.prompt}</strong>{turn.expected && <p>{L("参考答案", "Reference")}: {turn.expected}</p>}</div><div className="button-row"><Button variant="ghost" icon={RotateCcw} disabled={!ready || busy} onClick={() => void generate(index)}>{L("重新生成", "Regenerate")}</Button><CopyButton text={turnMarkdown(turn, language)} /></div></div><details className="source-details"><summary>{L("本轮请求", "Request details")}</summary><pre>{JSON.stringify({prompt_mode: turn.request.prompt_mode, system_prompt: turn.request.system_prompt}, null, 2)}</pre></details><div className="playground-responses">{(["before", "after"] as const).map(side => <section key={side} className={"playground-response " + side}><header><span>{side === "before" ? L("手术前 · 原始模型", "Before surgery · Original") : L("手术后", "After surgery")}</span><small>{side === "before" ? turn.source.before : methodLabel(turn.source.method)}</small></header><div className="playground-answer"><TextDiff before={turn.result.before.text} after={turn.result.after.text} side={side} enabled={highlight} /></div><footer>{turn.result[side].latency_ms.toLocaleString()} ms · {turn.result[side].tokens} tokens{turn.result[side].finish_reason === "stopped" ? L(" · 已停止", " · Stopped") : ""}</footer></section>)}</div></article>)}</div>
      <form className="playground-composer" onSubmit={e => {e.preventDefault(); void generate();}}><label htmlFor="live-prompt">{L("问题或待补全的文本", "Question or text to complete")}</label><textarea id="live-prompt" ref={input} rows={3} maxLength={16000} value={prompt} placeholder={L("输入问题，Ctrl / ⌘ + Enter 发送", "Enter a prompt. Ctrl / ⌘ + Enter to compare")} onChange={e => {setPrompt(e.target.value); setExpected(undefined);}} onKeyDown={e => {if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {e.preventDefault(); void generate();}}} /><div className="playground-send-row"><span className="muted">{ready ? L("两侧使用相同的随机种子和生成参数。", "Both models use the same seed and decoding settings.") : L("加载就绪后即可发送。", "Load models before sending.")}</span>{generating || status.state === "generating" ? <Button variant="secondary" type="button" icon={Square} disabled={stopping} onClick={() => void stop()}>{stopping ? L("正在停止", "Stopping") : L("停止", "Stop")}</Button> : <Button type="submit" icon={Send} disabled={!ready || busy || !prompt.trim()}>{L("发送对比", "Compare")}</Button>}</div></form>
    </section>
  </div>;
}
