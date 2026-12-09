// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { ConfigurationReview } from "./ConfigurationReview";
import type { ConfigurationReview as Review } from "../types";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const container = document.createElement("div");
document.body.append(container);
const root = createRoot(container);
const report: Review = {
  valid: true, review_hash: "a".repeat(64), model: { source: "local-model", num_hidden_layers: 36, model_type: "qwen2" },
  method: "MEMITEditor", datasets: [], warnings: [], errors: [],
  parameters: [{ key: "trainer.method_args.layers", value: [4, 5], source: "recipe_default", active: true }],
};
afterEach(() => { act(() => root.render(null)); });

it("requires a user action instead of confirming a valid preview automatically", () => {
  const confirm = vi.fn();
  act(() => root.render(<ConfigurationReview report={report} language="zh" confirmed={false} onConfirm={confirm} onApply={vi.fn()} />));
  const checkbox = container.querySelector<HTMLInputElement>('input[type="checkbox"]')!;
  expect(checkbox.checked).toBe(false);
  expect(confirm).not.toHaveBeenCalled();
  act(() => checkbox.click());
  expect(confirm).toHaveBeenCalledWith(true);
});

it("invalidates a review as soon as a layer is edited and applies the new value", () => {
  const confirm = vi.fn(), apply = vi.fn();
  act(() => root.render(<ConfigurationReview report={report} language="en" confirmed={false} onConfirm={confirm} onApply={apply} />));
  const input = container.querySelector<HTMLInputElement>('input:not([type="checkbox"])')!;
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "[8,9]");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(confirm).toHaveBeenCalledWith(false);
  expect(container.querySelector<HTMLInputElement>('input[type="checkbox"]')!.disabled).toBe(true);
  act(() => container.querySelector<HTMLButtonElement>('[data-action="apply-parameters"]')!.click());
  expect(apply).toHaveBeenCalledWith({ "trainer.method_args.layers": [8, 9] });
});

it("blocks confirmation for invalid preflight results", () => {
  act(() => root.render(<ConfigurationReview report={{ ...report, valid: false }} language="en" confirmed={false} onConfirm={vi.fn()} onApply={vi.fn()} />));
  expect(container.querySelector<HTMLInputElement>('input[type="checkbox"]')!.disabled).toBe(true);
});

it("shows inherited but unused layers without allowing edits", () => {
  const inactive = { ...report, method: "IKEEditor", parameters: report.parameters.map(p => ({ ...p, active: false })) };
  act(() => root.render(<ConfigurationReview report={inactive} language="zh" confirmed={false} onConfirm={vi.fn()} onApply={vi.fn()} />));
  expect(container.querySelector<HTMLInputElement>('input:not([type="checkbox"])')!.disabled).toBe(true);
  expect(container.textContent).toContain("当前方法或模式不使用");
});

it("toggles multiple layers in sorted order and resets to the recipe", () => {
  const confirm = vi.fn(), apply = vi.fn();
  act(() => root.render(<ConfigurationReview report={report} language="en" confirmed={false} onConfirm={confirm} onApply={apply} />));
  act(() => container.querySelector<HTMLButtonElement>('[aria-label="Layer 2"]')!.click());
  expect(container.querySelector<HTMLInputElement>('input:not([type="checkbox"])')!.value).toBe("[2,4,5]");
  act(() => container.querySelector<HTMLButtonElement>('[aria-label="Layer 4"]')!.click());
  expect(container.querySelector<HTMLInputElement>('input:not([type="checkbox"])')!.value).toBe("[2,5]");
  expect(confirm).toHaveBeenCalledWith(false);
  act(() => [...container.querySelectorAll<HTMLButtonElement>("button")].find(b => b.textContent === "Reset")!.click());
  expect(container.querySelector<HTMLInputElement>('input:not([type="checkbox"])')!.value).toBe("[4,5]");
});
it("single integer layers use single selection", () => {
  const single = { ...report, parameters: [{ ...report.parameters[0], key: "trainer.method_args.layer", value: 5 }] };
  const apply = vi.fn();
  act(() => root.render(<ConfigurationReview report={single} language="en" confirmed={false} onConfirm={vi.fn()} onApply={apply} />));
  act(() => container.querySelector<HTMLButtonElement>('[aria-label="Layer 7"]')!.click());
  expect(container.querySelectorAll('.layer-grid [aria-pressed="true"]')).toHaveLength(1);
  act(() => container.querySelector<HTMLButtonElement>('[data-action="apply-parameters"]')!.click());
  expect(apply).toHaveBeenCalledWith({ "trainer.method_args.layer": 7 });
});
it("keeps manual layer input and disabled grids synchronized", () => {
  act(() => root.render(<ConfigurationReview report={report} language="en" confirmed={false} onConfirm={vi.fn()} onApply={vi.fn()} />));
  const input = container.querySelector<HTMLInputElement>('input:not([type="checkbox"])')!;
  for (const value of ["[", "[8,9]"]) act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect([...container.querySelectorAll('.layer-grid [aria-pressed="true"]')].map(b => b.textContent)).toEqual(["8", "9"]);
  act(() => root.render(<ConfigurationReview report={{ ...report, parameters: report.parameters.map(p => ({ ...p, active: false })) }} language="en" confirmed={false} onConfirm={vi.fn()} onApply={vi.fn()} />));
  expect([...container.querySelectorAll<HTMLButtonElement>(".layer-grid button")].every(b => b.disabled)).toBe(true);
});
