// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Workbench } from "./Workbench";
import { I18nProvider, useI18n } from "../i18n";
import { TaskDraftProvider } from "../state/TaskDraft";
import { api } from "../api";
import type { Catalog, Recipe } from "../types";

vi.mock("../api", () => ({ api: Object.fromEntries(
  ["catalog", "providers", "demos", "skills", "responseExamples", "compose", "plan", "run", "startRun"].map(key => [key, vi.fn()])
) }));
vi.mock("../components/AgentSession", () => ({ AgentSession: () => null }));
vi.mock("../components/DataUpload", () => ({ DataUpload: () => null }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
let container: HTMLDivElement;
let root: ReturnType<typeof createRoot>;
const recipe = (id: string, model: string, trainer: string, experiment: string): Recipe => ({
  id, model, trainer, experiment, datasets: { edit: "CounterFact_edit" }, evaluation: "edit",
  operation: "edit", modality: "text", knowledge_types: ["fact"], status: "configured", default_runnable: true
});
const current = recipe("builtin-counterfact-anyedit-qwen25-7b-workbench", "Qwen2.5-7B-Instruct", "edit/AnyEdit", "edit/counterfact/workbench");
const legacy = recipe("builtin-counterfact-ft-gpt2-workbench", "gpt2", "edit/FT", "edit/counterfact/gpt2_ft_workbench");
const catalog: Catalog = {
  schema_version: "1.0", operations: [{ id: "edit", label: { en: "Editing", zh: "编辑" }, accent: "", metrics: [] }],
  models: [current, legacy].map(item => ({ id: item.model, modality: "text", local: false, status: "configured" })),
  trainers: { unlearning: [], inject: [], edit: [current, legacy].map(item => ({ id: item.trainer, modality: "text", status: "configured" })) },
  datasets: [{ id: "CounterFact_edit", modality: "text", operations: ["edit"], handlers: [], status: "configured" }],
  evaluations: ["edit"], experiments: [], recipes: [legacy, current]
};
function Harness() {
  const [visible, show] = useState(true);
  const { toggleLanguage } = useI18n();
  return <><button onClick={() => show(old => !old)}>Navigate</button><button onClick={toggleLanguage}>Language</button>{visible && <Workbench />}</>;
}
const click = async (text: string) => act(async () => {
  const button = [...container.querySelectorAll("button")].find(item => item.textContent === text);
  expect(button).toBeDefined(); button!.click();
});
beforeEach(() => {
  vi.clearAllMocks(); localStorage.clear();
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  vi.mocked(api.catalog).mockResolvedValue(catalog);
  vi.mocked(api.providers).mockResolvedValue({ providers: [], agent_skills: 12, bound_skills: 5 });
  vi.mocked(api.skills).mockResolvedValue({ skills: [], count: 0 });
  vi.mocked(api.responseExamples).mockResolvedValue({ count: 1, examples: [{
    id: "legacy", operation: "edit", model: "gpt2", method: "FT", dataset: "CounterFact_edit",
    prompt: "Legacy GPT-2 prompt", expected: "English", before_response: "French", after_response: "English",
    outcome: { en: "A legacy result", zh: "历史结果" }, evidence_level: "verified_smoke",
    sources_available: true, source_artifacts: [], decoding: {}
  }] });
  vi.mocked(api.demos).mockResolvedValue({ demos: [{
    slug: "legacy", path: "legacy", title: { en: "Legacy GPT-2 metrics", zh: "旧 GPT-2 指标" },
    summary: { en: "", zh: "" }, result: { id: "old", name: "old", path: "legacy", operation: "edit",
      status: "completed", evidence_level: "verified_smoke", updated_at: 0, metrics: [], files: [], timeline: [],
      metadata: { comparison: { model: "gpt2", method: "FT", dataset: "CounterFact_edit" } } }
  }] });
  vi.mocked(api.compose).mockImplementation(async request => ({
    valid: true, returncode: 0, command: `python src/surgery.py experiment=${request.recipe_id === current.id ? current.experiment : legacy.experiment}`,
    preview_command: "", resolved_config: "", stderr: "", request
  }));
});
afterEach(() => { act(() => root.unmount()); container.remove(); });
async function render(language: "en" | "zh" = "en") {
  localStorage.setItem("know-surgery-language", language);
  await act(async () => root.render(<MemoryRouter><I18nProvider><TaskDraftProvider><Harness /></TaskDraftProvider></I18nProvider></MemoryRouter>));
}
it.each(["en", "zh"] as const)("starts with Qwen/AnyEdit/CounterFact and previews that recipe in %s", async language => {
  await render(language);
  const selectors = container.querySelectorAll<HTMLSelectElement>(".recipe-picker select");
  expect([...selectors].map(item => item.value)).toEqual([current.model, current.trainer, current.id]);
  expect(container.querySelector(".task-summary")?.textContent).toContain("edit/counterfact/workbench");
  expect(container.querySelector(".task-summary")?.textContent).toContain("4 ");
  expect(container.querySelector(".reference-example")).toBeNull();
  expect(container.querySelector(".demo-section")).toBeNull();
  expect(container.querySelector<HTMLTextAreaElement>(".intent-input")?.value).toContain("AnyEdit");
  await click(language === "zh" ? "组合配置" : "Preview configuration");
  expect(api.compose).toHaveBeenCalledWith(expect.objectContaining({ recipe_id: current.id, operation: "edit", smoke: false }));
  expect(container.querySelector(".compose-output")?.textContent).toContain("experiment=edit/counterfact/workbench");
});
it("preserves an explicit legacy selection across navigation and language changes", async () => {
  await render();
  await act(async () => {
    const select = container.querySelector<HTMLSelectElement>(".recipe-picker select")!;
    select.value = "gpt2"; select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  expect(container.querySelector(".reference-example")?.textContent).toContain("Legacy GPT-2 prompt");
  await click("Navigate"); await click("Navigate"); await click("Language");
  expect(container.querySelector<HTMLSelectElement>(".recipe-picker select")?.value).toBe("gpt2");
  await click("组合配置");
  expect(api.compose).toHaveBeenCalledWith(expect.objectContaining({ recipe_id: legacy.id }));
  expect(container.querySelector(".compose-output")?.textContent).toContain(legacy.experiment);
});

it("switches modality visibly and previews only the selected modality's configuration", async () => {
  const mm: Recipe = {...current, id: "mm-recipe", model: "Qwen-VL", trainer: "edit/MM_IKE", modality: "multimodal", datasets: {edit: "MMEdit"}, evaluation: "mm_edit"};
  vi.mocked(api.catalog).mockResolvedValue({...catalog,
    recipes: [...catalog.recipes, mm],
    models: [...catalog.models, {id: mm.model, modality: "multimodal", local: true, status: "configured"}],
    trainers: {...catalog.trainers, edit: [...catalog.trainers.edit, {id: mm.trainer, modality: "multimodal", status: "configured"}]},
    datasets: [...catalog.datasets, {id: "MMEdit", modality: "multimodal", operations: ["edit"], handlers: [], status: "configured"}]
  });
  await render();
  await click("Image + Text");
  expect(container.querySelector("#operation-edit")?.textContent).toContain("MM Edit");
  expect([...container.querySelectorAll<HTMLSelectElement>(".recipe-picker select")].map(item => item.value)).toEqual([mm.model, mm.trainer, mm.id]);
  await click("Preview configuration");
  expect(api.compose).toHaveBeenCalledWith(expect.objectContaining({recipe_id: mm.id, modality: "multimodal"}));
  await click("Text");
  expect(container.querySelector("#operation-edit")?.textContent).toContain("Editing");
  expect([...container.querySelectorAll<HTMLSelectElement>(".recipe-picker select")].map(item => item.value)).toEqual([current.model, current.trainer, current.id]);
});

it("keeps both panels and the intent mounted, supports arrow keys, and retains draft text", async () => {
  await render();
  const config = container.querySelector<HTMLElement>("#panel-config")!, agent = container.querySelector<HTMLElement>("#panel-agent")!;
  expect(config.hidden).toBe(false); expect(agent.hidden).toBe(true);
  const tab = container.querySelector<HTMLButtonElement>("#mode-config")!;
  await act(async () => { tab.focus(); tab.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })); });
  expect(agent.hidden).toBe(false); expect(config.hidden).toBe(true);
  const input = container.querySelector<HTMLTextAreaElement>(".intent-input")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(input, "Keep my exact request");
    input.dispatchEvent(new Event("input", { bubbles: true }));
    container.querySelector<HTMLButtonElement>("#mode-config")!.click();
  });
  expect(input.value).toBe("Keep my exact request");
  expect(container.querySelector(".readiness-pill")?.textContent).toBe("Not previewed");
});
it("requires review, sends both hashes, advances a real run state and stops polling at a terminal state", async () => {
  vi.useFakeTimers();
  try {
    const report = { valid: true, review_hash: "review-hash", method: "AnyEdit", model: { source: "qwen", model_type: "qwen2", num_hidden_layers: 28 }, parameters: [], datasets: [], errors: [], warnings: [] };
    vi.mocked(api.compose).mockImplementation(async request => ({ valid: true, returncode: 0, command: "python src/surgery.py", preview_command: "", resolved_config: "", stderr: "", request, preview_hash: "preview-hash", preflight: report }));
    const record = { id: "test-run", status: "running", task_name: "test" } as Awaited<ReturnType<typeof api.run>>;
    vi.mocked(api.startRun).mockResolvedValue(record);
    vi.mocked(api.run).mockResolvedValue({ ...record, status: "succeeded" });
    await render(); await click("Preview configuration");
    expect(container.querySelector(".readiness-pill")?.textContent).toBe("Awaiting preflight confirmation");
    const runButton = [...container.querySelectorAll<HTMLButtonElement>("button")].find(b => b.textContent === "Run task")!;
    expect(runButton.disabled).toBe(true);
    await act(async () => container.querySelector<HTMLInputElement>('.parameter-editor input[type="checkbox"]')!.click());
    expect(container.querySelector(".readiness-pill")?.textContent).toBe("Ready to run");
    await act(async () => runButton.click());
    expect(api.startRun).toHaveBeenCalledWith(expect.objectContaining({ preview_hash: "preview-hash", reviewed_config_hash: "review-hash" }));
    await act(async () => vi.advanceTimersByTimeAsync(3000));
    expect(container.querySelector('.task-progress li:last-child a')?.getAttribute("href")).toBe("/runs?selected=test-run");
    expect(container.querySelector(".readiness-pill")?.textContent).toContain("Run started");
    await act(async () => vi.advanceTimersByTimeAsync(9000));
    expect(api.run).toHaveBeenCalledTimes(1);
  } finally { vi.useRealTimers(); }
});
it("shows unapplied JSON edits and invalidates the preview", async () => {
  await render();
  const input = container.querySelector<HTMLTextAreaElement>('[aria-describedby="parameter-editor-help"]')!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(input, '{"max_edits":2}');
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(container.querySelector(".readiness-pill")?.textContent).toBe("Unapplied parameter edits");
});

it("keeps the core form available when a supporting endpoint is pending or fails", async () => {
  let fail!: (e: Error) => void;
  vi.mocked(api.skills).mockImplementationOnce(() => new Promise((_, reject) => { fail = reject; }));
  await render();
  expect(container.querySelector(".recipe-picker select")).not.toBeNull();
  await act(async () => fail(new Error("Skill inventory unavailable")));
  expect(container.textContent).toContain("Some supporting resources could not be loaded");
  await click("Preview configuration");
  expect(api.compose).toHaveBeenCalledWith(expect.objectContaining({recipe_id: current.id}));
});

it("translates the selected long-text preset, preserves custom text and hides text-only options in multimodal mode", async () => {
  const longRecipe = {...current, id: "builtin-unke-anyedit-qwen25-7b"};
  vi.mocked(api.catalog).mockResolvedValue({...catalog, recipes: [...catalog.recipes, longRecipe]});
  await render();
  await click("Agent Planner");
  await click("Long-text editing · 7B · AnyEdit");
  const input = container.querySelector<HTMLTextAreaElement>(".intent-input")!;
  expect(input.value).toContain("Edit 1 UnKE_edit");
  await click("Language");
  expect(input.value).toContain("编辑 1 条 UnKE_edit");
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(input, "我的专用目标");
    input.dispatchEvent(new Event("input", {bubbles: true}));
  });
  await click("Language");
  expect(input.value).toBe("我的专用目标");
  await click("Image + Text");
  expect(container.querySelectorAll(".intent-presets button")).toHaveLength(1);
});

it("previews the registered image-text experiment when no matching recipe exists", async () => {
  const id = "unlearn/multimodal/mllmu_npo_rt_qwen25vl3b";
  vi.mocked(api.catalog).mockResolvedValue({...catalog, operations: [...catalog.operations, {
    id: "unlearning", label: {en: "Unlearning", zh: "遗忘"}, metrics: [], accent: ""
  }], experiments: [{id, modality: "multimodal", operation: "unlearning", status: "configured"}]});
  await render(); await click("Image + Text");
  await act(async () => container.querySelector<HTMLButtonElement>("#operation-unlearning")!.click());
  expect(container.querySelector(".task-summary .operation-multimodal")).not.toBeNull();
  await click("Preview configuration");
  expect(api.compose).toHaveBeenCalledWith(expect.objectContaining({experiment: id, smoke: true, modality: "multimodal"}));
});
