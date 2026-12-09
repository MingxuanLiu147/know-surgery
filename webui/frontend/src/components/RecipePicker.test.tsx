// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { RecipePicker } from "./RecipePicker";
import type { Recipe } from "../types";

vi.mock("../i18n", () => ({ useI18n: () => ({ language: "en", t: (key: string) => key }) }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const container = document.createElement("div");
document.body.append(container);
const root = createRoot(container);
const recipe = (id: string, model: string, trainer: string, dataset: string): Recipe => ({
  id, model, trainer, datasets: { edit: dataset }, operation: "edit", modality: "text",
  experiment: id, evaluation: "edit", knowledge_types: ["fact"], status: "configured", default_runnable: true
});
const recipes = [recipe("llama-memit", "Llama", "edit/MEMIT", "CounterFact"),
  recipe("qwen-ft", "Qwen", "edit/FT", "zsRE"), recipe("qwen-memit", "Qwen", "edit/MEMIT", "CounterFact"),
  recipe("phi-ft", "Phi", "edit/FT", "zsRE")];
afterEach(() => act(() => root.render(null)));
function Harness() {
  const [value, setValue] = useState(recipes[0].id);
  return <RecipePicker recipes={recipes} value={value} onChange={recipe => setValue(recipe.id)} onCustomize={() => {}} />;
}
const change = (index: number, value: string) => act(() => {
  const select = container.querySelectorAll("select")[index];
  select.value = value; select.dispatchEvent(new Event("change", { bubbles: true }));
});
it("preserves the method and dataset when the next model has a matching registered recipe", () => {
  act(() => root.render(<Harness />)); change(0, "Qwen");
  expect(container.querySelectorAll("select")[1].value).toBe("edit/MEMIT");
  expect(container.querySelectorAll("select")[2].value).toBe("qwen-memit");
});
it("switches to a complete registered recipe when the next model lacks the current method", () => {
  act(() => root.render(<Harness />)); change(0, "Phi");
  expect(container.querySelectorAll("select")[1].value).toBe("edit/FT");
  expect(container.querySelectorAll("select")[2].value).toBe("phi-ft");
  expect([...container.querySelectorAll("select")[1].options].map(item => item.value)).not.toContain("edit/MEMIT");
});
