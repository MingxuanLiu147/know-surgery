// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Extensions } from "./Extensions";
import { I18nProvider, useI18n } from "../i18n";
import { api } from "../api";
import type { Catalog, Operation } from "../types";

vi.mock("../api", () => ({api: {catalog: vi.fn(), skills: vi.fn()}}));
(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT: boolean}).IS_REACT_ACT_ENVIRONMENT = true;
const operations: Operation[] = ["unlearning", "inject", "edit"];
const catalog: Catalog = {
  schema_version: "1", operations: [], models: [], recipes: [], experiments: [], evaluations: [],
  trainers: Object.fromEntries(operations.map(operation => [operation, [
    {id: `${operation}/TextMethod`, modality: "text", status: "configured"},
    {id: `${operation}/MMMethod`, modality: "multimodal", status: "configured"}
  ]])) as Catalog["trainers"],
  datasets: operations.flatMap(operation => (["text", "multimodal"] as const).map(modality => ({
    id: `${operation}-${modality}-data`, modality, operations: [operation], handlers: ["Handler"], status: "configured"
  })))
};
let container: HTMLDivElement;
let root: ReturnType<typeof createRoot>;
beforeEach(() => {vi.clearAllMocks(); localStorage.clear(); container = document.createElement("div"); document.body.append(container); root = createRoot(container); vi.mocked(api.catalog).mockResolvedValue(catalog); vi.mocked(api.skills).mockResolvedValue({skills: [], count: 0});});
afterEach(() => {act(() => root.unmount()); container.remove();});
async function click(text: string) {const item = [...container.querySelectorAll<HTMLButtonElement>("button")].find(button => button.textContent === text); expect(item).toBeDefined(); await act(async () => item!.click());}
function Harness() {
  const {toggleLanguage} = useI18n();
  return <><button onClick={toggleLanguage}>Language</button><Extensions /></>;
}
async function render(language: "en" | "zh") {localStorage.setItem("know-surgery-language", language); await act(async () => root.render(<MemoryRouter><I18nProvider><Harness /></I18nProvider></MemoryRouter>));}
it.each(["en", "zh"] as const)("combines modality and operation filters for methods and datasets in %s", async language => {
  const zh = language === "zh";
  await render(language);
  await click(zh ? "方法" : "Method");
  expect(container.querySelectorAll("tbody tr")).toHaveLength(6);
  await click(zh ? "图文多模态" : "Image + Text");
  expect(container.querySelectorAll("tbody tr")).toHaveLength(3);
  for (const [operation, label] of [["edit", zh ? "编辑" : "Editing"], ["unlearning", zh ? "遗忘" : "Unlearning"], ["inject", zh ? "注入" : "Injection"]]) {
    await click(label);
    expect(container.querySelectorAll("tbody tr")).toHaveLength(1);
    expect(container.querySelector("tbody")?.textContent).toContain(`${operation}/MMMethod`);
    expect(container.querySelector("tbody .operation-multimodal")).not.toBeNull();
  }
  await click(zh ? "数据集" : "Dataset");
  expect(container.querySelectorAll("tbody tr")).toHaveLength(1);
  expect(container.querySelector("tbody")?.textContent).toContain("inject-multimodal-data");
  await click(zh ? "文本" : "Text");
  expect(container.querySelectorAll("tbody tr")).toHaveLength(1);
  expect(container.querySelector("tbody")?.textContent).toContain("inject-text-data");
  expect(container.querySelector("tbody .operation-multimodal")).toBeNull();
  expect(container.querySelector(".catalog-summary")?.textContent).toContain(zh ? "3 文本 · 3 多模态" : "3 text · 3 multimodal");
});

it("keeps the active tab and loaded catalog when language changes and finds skills by their Chinese names", async () => {
  vi.mocked(api.skills).mockResolvedValue({ skills: [{
    id: "smoke-test", description: "Compose", category: "validation", status: "configured", has_runtime: true
  }], count: 1 });
  await render("en"); await click("Dataset"); await click("Language");
  expect(container.querySelector("#registry-tab-datasets")?.getAttribute("aria-selected")).toBe("true");
  expect(api.catalog).toHaveBeenCalledTimes(1);
  expect(api.skills).toHaveBeenCalledTimes(1);
  await act(async () => container.querySelector<HTMLButtonElement>("#registry-tab-skills")!.click());
  const input = container.querySelector<HTMLInputElement>(".search-field input")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "检查配置与输入");
    input.dispatchEvent(new Event("input", {bubbles: true}));
  });
  expect(container.querySelector(".skill-card strong")?.textContent).toBe("smoke-test");
});

it("opens and collapses the complete Skill description from a keyboard button", async () => {
  vi.mocked(api.skills).mockResolvedValue({ skills: [{ id: "inspect-repo", description: "Inspect available registry entries", category: "inspection", status: "configured", has_runtime: true }], count: 1 });
  await render("en");
  const toggle = container.querySelector<HTMLButtonElement>(".skill-card [aria-controls]")!;
  expect(toggle.getAttribute("aria-expanded")).toBe("false");
  await act(async () => toggle.click());
  expect(toggle.getAttribute("aria-expanded")).toBe("true");
  expect(document.getElementById(toggle.getAttribute("aria-controls")!)?.textContent).toBeTruthy();
  await act(async () => toggle.click());
  expect(toggle.getAttribute("aria-expanded")).toBe("false");
});
