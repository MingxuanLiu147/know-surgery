// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Playground } from "./Playground";
import { I18nProvider, useI18n } from "../i18n";
import { api } from "../api";
import type { PlaygroundCheckpoint, PlaygroundStatus, PlaygroundResponse } from "../types";

vi.mock("../api", () => ({api: Object.fromEntries(["playgroundCheckpoints", "playgroundStatus", "playgroundLoad", "playgroundUnload", "playgroundGenerate", "playgroundStop"].map(key => [key, vi.fn()]))}));
(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT: boolean}).IS_REACT_ACT_ENVIRONMENT = true;
let container: HTMLDivElement;
let root: ReturnType<typeof createRoot>;
const checkpoints: PlaygroundCheckpoint[] = ["edit", "inject", "unlearning"].map((operation, index) => ({id: String(index).repeat(16), tier: "featured", name: `run-${operation}`, relative_path: `saves/${operation}/run`, after_path: "/saved/run", before_path: "/models/base", before_label: "base-model", before_available: true, operation: operation as PlaygroundCheckpoint["operation"], method: index ? "LoRA" : "WISE", artifact_type: index ? "peft_adapter" : "edit_artifact", updated_at: "2026-12-03T00:00:00Z", default_prompt_mode: operation === "edit" ? "completion" : "chat", sample_prompts: [{category: "target", prompt: "The capital is", expected: "Paris"}]}));
const idle: PlaygroundStatus = {state: "idle", checkpoint_id: null, before_label: null, after_label: null};
const ready: PlaygroundStatus = {...idle, state: "ready", checkpoint_id: checkpoints[0].id, before_label: "base-model", after_label: "run-edit", load_mode: "dual"};
const response: PlaygroundResponse = {before: {text: "It is Rome.", tokens: 4, latency_ms: 120, finish_reason: "eos"}, after: {text: "It is Paris.", tokens: 4, latency_ms: 121, finish_reason: "eos"}, decoding: {prompt_mode: "completion", system_prompt: "", max_new_tokens: 128, do_sample: false, temperature: .7, top_p: .9, seed: 42}, load_mode: "dual"};
const button = (text: string) => [...container.querySelectorAll<HTMLButtonElement>("button")].find(item => item.textContent === text)!;
const click = async (text: string) => {expect(button(text)).toBeDefined(); await act(async () => button(text).click());};
async function typePrompt(value: string) {await act(async () => {const input = container.querySelector<HTMLTextAreaElement>("#live-prompt")!; Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(input, value); input.dispatchEvent(new Event("input", {bubbles: true}));});}
function Harness() {const {toggleLanguage} = useI18n(); return <><button onClick={toggleLanguage}>Language</button><Playground /></>;}
async function render(language = "en") {localStorage.setItem("know-surgery-language", language); await act(async () => root.render(<MemoryRouter><I18nProvider><Harness /></I18nProvider></MemoryRouter>));}
beforeEach(() => {
  vi.clearAllMocks(); localStorage.clear();
  container = document.createElement("div"); document.body.append(container); root = createRoot(container);
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints, local_models: []});
  vi.mocked(api.playgroundStatus).mockResolvedValue(idle);
  vi.mocked(api.playgroundLoad).mockResolvedValue(ready);
  vi.mocked(api.playgroundUnload).mockResolvedValue(idle);
  vi.mocked(api.playgroundGenerate).mockResolvedValue(response);
  vi.mocked(api.playgroundStop).mockResolvedValue({...ready, state: "generating"});
});
afterEach(() => {act(() => root.unmount()); container.remove(); vi.useRealTimers();});

it("opens without loading weights and filters real checkpoints", async () => {
  await render();
  expect(api.playgroundLoad).not.toHaveBeenCalled();
  await typePrompt("Question");
  expect(button("Compare").disabled).toBe(true);
  await click("Injection 1");
  const selector = container.querySelector<HTMLSelectElement>(".playground-artifact select")!;
  expect([...selector.options].map(o => o.text)).toEqual(["Select saved weights", "LoRA · base-model · run-inject"]);
  expect(selector.value).toBe(checkpoints[1].id);
  expect(button("Chat").getAttribute("aria-pressed")).toBe("true");
});
it("explicitly loads, generates actual API responses with diff and unloads", async () => {
  await render(); await click("Load Models");
  expect(container.querySelector(".playground-catalog")).toBeNull();
  expect(button("Switch model")).toBeDefined();
  expect(api.playgroundLoad).toHaveBeenCalledWith(expect.objectContaining({checkpoint_id: checkpoints[0].id, dtype: "auto"}));
  vi.mocked(api.playgroundStatus).mockResolvedValue(ready);
  await typePrompt("The capital is"); await click("Compare");
  expect(api.playgroundGenerate).toHaveBeenCalledWith(expect.objectContaining({prompt_mode: "completion", seed: 42, do_sample: false, messages: [{role: "user", content: "The capital is"}]}));
  expect(container.querySelector(".before del")?.textContent).toBe("Rome");
  expect(container.querySelector(".after ins")?.textContent).toBe("Paris");
  await click("Chat");
  expect(button("Chat").getAttribute("aria-pressed")).toBe("true");
  await typePrompt("Why?"); await click("Compare");
  expect(vi.mocked(api.playgroundGenerate).mock.calls[1][0].messages).toEqual([{role: "user", content: "The capital is"}, {role: "assistant", content: "It is Rome."}, {role: "user", content: "Why?"}]);
  await click("Unload");
  expect(api.playgroundUnload).toHaveBeenCalledTimes(1);
  expect(container.querySelector('[role="status"]')?.textContent).toContain("Idle");
  expect(button("Compare").disabled).toBe(true);
});
it("polls asynchronous load and stops at ready", async () => {
  vi.useFakeTimers();
  vi.mocked(api.playgroundLoad).mockResolvedValue({...ready, state: "loading"});
  await render(); await click("Load Models");
  expect(button("Loading").disabled).toBe(true);
  vi.mocked(api.playgroundStatus).mockResolvedValue(ready);
  await act(async () => vi.advanceTimersByTimeAsync(700));
  expect(container.querySelector('[role="status"]')?.textContent).toBe("Ready");
  const count = vi.mocked(api.playgroundStatus).mock.calls.length;
  await act(async () => vi.advanceTimersByTimeAsync(6000));
  expect(api.playgroundStatus).toHaveBeenCalledTimes(count);
});
it("switches all principal controls between Chinese and English", async () => {
  await render("zh");
  expect(button("加载模型")).toBeDefined(); expect(button("发送对比")).toBeDefined();
  expect(container.querySelector("h1")?.textContent).toBe("模型对比");
  await click("Language");
  expect(button("Load Models")).toBeDefined(); expect(button("Compare")).toBeDefined();
  expect(container.querySelector("h1")?.textContent).toBe("Model Compare");
});
it("blocks concurrent generation, sends stop, and renders the stopped result", async () => {
  let resolve!: (value: PlaygroundResponse) => void;
  vi.mocked(api.playgroundGenerate).mockImplementation(() => new Promise(r => {resolve = r;}));
  await render(); await click("Load Models"); await typePrompt("Prompt"); await click("Compare");
  expect(api.playgroundGenerate).toHaveBeenCalledTimes(1);
  expect(button("Compare")).toBeUndefined();
  await click("Stop"); expect(api.playgroundStop).toHaveBeenCalledTimes(1);
  expect(button("Stopping").disabled).toBe(true);
  vi.mocked(api.playgroundStatus).mockResolvedValue(ready);
  await act(async () => resolve({...response, before: {...response.before, finish_reason: "stopped"}}));
  expect(container.querySelector(".before footer")?.textContent).toContain("Stopped");
});
it("shows load failure without pretending the model is ready", async () => {
  vi.mocked(api.playgroundLoad).mockRejectedValue(new Error("Saved weights are missing"));
  await render(); await click("Load Models");
  expect(container.textContent).toContain("Saved weights are missing");
  expect(button("Compare").disabled).toBe(true);
});

it("features only selected checkpoints while retaining searchable history", async () => {
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [
    {...checkpoints[0], tier: "featured", dataset_label: "CounterFact", verified_diff: true},
    {...checkpoints[1], tier: "auxiliary"}
  ], local_models: []});
  await render();
  expect(container.querySelectorAll(".checkpoint-card")).toHaveLength(1);
  expect(container.querySelector(".checkpoint-card")?.textContent).toContain("CounterFact");
  expect(container.querySelector(".checkpoint-verified")?.textContent).toBe("Verified diff");
  expect(container.querySelector<HTMLDetailsElement>(".checkpoint-history")?.open).toBe(false);
  expect(container.querySelectorAll(".checkpoint-history select option")).toHaveLength(3);
  expect(api.playgroundLoad).not.toHaveBeenCalled();
});

it("uses the saved prompt protocol and generation limit for a selected checkpoint", async () => {
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [
    {...checkpoints[0], default_prompt_mode: "chat", default_system_prompt: "You are a helpful assistant.", default_max_new_tokens: 96}
  ], local_models: []});
  await render(); await click("Load Models");
  vi.mocked(api.playgroundStatus).mockResolvedValue(ready);
  await typePrompt("A saved probe"); await click("Compare");
  expect(api.playgroundGenerate).toHaveBeenCalledWith(expect.objectContaining({
    prompt_mode: "chat", system_prompt: "You are a helpful assistant.", max_new_tokens: 96
  }));
});

it("copies the stored request with Chinese headings after controls change", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", {configurable: true, value: {writeText}});
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [
    {...checkpoints[0], default_prompt_mode: "chat", default_system_prompt: "system\n原文"}
  ], local_models: []});
  await render("zh"); await click("加载模型");
  vi.mocked(api.playgroundStatus).mockResolvedValue(ready);
  await typePrompt("问题"); await click("发送对比"); await click("原始续写");
  const turn = container.querySelector(".playground-turn")!;
  const settings = JSON.parse(turn.querySelector(".source-details pre")!.textContent!);
  expect(settings).toEqual({prompt_mode: "chat", system_prompt: "system\n原文"});
  await act(async () => turn.querySelector<HTMLButtonElement>(".button-row button:last-child")!.click());
  expect(writeText.mock.calls[0][0]).toContain("#### 手术前");
  expect(writeText.mock.calls[0][0]).toContain('system_prompt: "system\\n原文"');
});
it("discards a late complete response after Stop", async () => {
  let finish!: (value: PlaygroundResponse) => void;
  vi.mocked(api.playgroundGenerate).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
  await render(); await click("Load Models"); await typePrompt("Late"); await click("Compare");
  await click("Stop");
  vi.mocked(api.playgroundStatus).mockResolvedValue(ready);
  await act(async () => finish(response));
  expect(container.querySelectorAll(".playground-turn")).toHaveLength(0);
});

it("keeps the active model while browsing, then unloads once when a different checkpoint is selected", async () => {
  await render();
  await click("Load Models");
  await click("Switch model");
  expect(api.playgroundUnload).not.toHaveBeenCalled();
  await click("Injection 1");
  expect(api.playgroundUnload).not.toHaveBeenCalled();
  await act(async () => container.querySelector<HTMLButtonElement>(".checkpoint-card")!.click());
  expect(api.playgroundUnload).toHaveBeenCalledTimes(1);
  expect(container.querySelector<HTMLSelectElement>(".playground-artifact select")?.value).toBe(checkpoints[1].id);
  expect(button("Load Models").disabled).toBe(false);
});
