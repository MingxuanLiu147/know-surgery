// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { Runs } from "./Runs";
import { I18nProvider } from "../i18n";
import { api } from "../api";
import type { ResultDetail } from "../types";

vi.mock("../api", () => ({ api: Object.fromEntries(["runs", "results", "result", "startRun", "playgroundCheckpoints"].map(key => [key, vi.fn()])) }));
vi.mock("../components/RunLog", () => ({ RunLog: () => <div className="job-log" /> }));
vi.mock("../components/CaseInspector", () => ({ CaseInspector: () => <div>Saved per-example outputs</div> }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const container = document.createElement("div"); document.body.append(container);
const root = createRoot(container);
afterEach(() => { act(() => root.render(null)); vi.clearAllMocks(); });

it("opens recorded CLI results as read only without creating a workbench job", async () => {
  const result: ResultDetail = { id: "published", name: "Four independent CounterFact edits", path: "demos/editing/counterfact_anyedit/results",
    operation: "edit", status: "success", evidence_level: "local_validation", updated_at: 0, metadata: {}, metrics: [], files: [], timeline: [] };
  vi.mocked(api.runs).mockResolvedValue({ runs: [] });
  vi.mocked(api.results).mockResolvedValue({ results: [result] });
  vi.mocked(api.result).mockResolvedValue(result);
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [], local_models: []});
  await act(async () => root.render(<MemoryRouter initialEntries={["/runs?result=published"]}><I18nProvider><Runs /></I18nProvider></MemoryRouter>));
  expect(api.result).toHaveBeenCalledWith("published");
  expect(container.textContent).toContain("Saved experiment result · Read only");
  expect(container.textContent).toContain("Saved per-example outputs");
  expect(container.querySelector(".job-log")).toBeNull();
  expect(container.querySelectorAll(".saved-results-index .run-list-row")).toHaveLength(1);
  expect(api.startRun).not.toHaveBeenCalled();
  expect(container.querySelector('a[href^="/playground"]')).toBeNull();
});

it("links only an exact saved weight directory to live comparison", async () => {
  const result = {id: "saved", name: "run", path: "saves/edit/run", operation: "edit", status: "success", evidence_level: "local_validation", updated_at: 0, metadata: {}, metrics: [], files: [], timeline: []} as ResultDetail;
  vi.mocked(api.runs).mockResolvedValue({runs: []});
  vi.mocked(api.results).mockResolvedValue({results: [result]});
  vi.mocked(api.result).mockResolvedValue(result);
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [{id: "1111111111111111", relative_path: result.path, after_path: "/repo/" + result.path} as Awaited<ReturnType<typeof api.playgroundCheckpoints>>["checkpoints"][number]], local_models: []});
  await act(async () => root.render(<MemoryRouter initialEntries={["/runs?result=saved"]}><I18nProvider><Runs /></I18nProvider></MemoryRouter>));
  expect(container.querySelector('a[href^="/playground"]')?.getAttribute("href")).toBe("/playground?checkpoint=1111111111111111");
  expect(api.startRun).not.toHaveBeenCalled();
});

it("ignores a stale saved-results response and reuses the checkpoint inventory when changing selection", async () => {
  let finish!: (response: Awaited<ReturnType<typeof api.results>>) => void;
  const a: ResultDetail = {id: "a", name: "smoke-test_a", path: "saves/edit/a", operation: "edit",
    status: "success", evidence_level: "verified_smoke", updated_at: 0, metadata: {}, metrics: [], files: [], timeline: []};
  const b = {...a, id: "b", name: "b"};
  vi.mocked(api.runs).mockResolvedValue({runs: []});
  vi.mocked(api.results).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; })).mockResolvedValue({results: [a, b]});
  vi.mocked(api.result).mockImplementation(async id => id === "a" ? a : b);
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [], local_models: []});
  await act(async () => root.render(<MemoryRouter><I18nProvider><Runs /></I18nProvider></MemoryRouter>));
  await act(async () => container.querySelector<HTMLButtonElement>(".section-header button")!.click());
  await act(async () => finish({results: []}));
  const rows = container.querySelectorAll<HTMLButtonElement>(".saved-results-index .run-list-row");
  expect(rows.length).toBe(2);
  expect(rows[0].textContent).toContain("smoke-test_a");
  await act(async () => rows[0].click());
  await act(async () => rows[1].click());
  expect(rows[1].getAttribute("aria-pressed")).toBe("true");
  expect(api.playgroundCheckpoints).toHaveBeenCalledTimes(1);
  const filters = [...container.querySelectorAll<HTMLButtonElement>(".filter-bar button")];
  expect(filters.map(item => item.textContent?.toLowerCase())).toEqual(expect.arrayContaining(["queued", "stopping", "interrupted"]));
  await act(async () => filters[1].click());
  expect(filters[1].getAttribute("aria-pressed")).toBe("true");
});

it("switches between the two lists with the keyboard and scopes its search", async () => {
  const item = { id: "a", name: "A selected model", path: "saved/aa", operation: "edit", status: "success", evidence_level: "configured", updated_at: 0, metadata: {}, metrics: [], files: [], timeline: [] } as ResultDetail;
  vi.mocked(api.runs).mockResolvedValue({runs: []});
  vi.mocked(api.results).mockResolvedValue({results: [item]});
  vi.mocked(api.result).mockResolvedValue(item);
  vi.mocked(api.playgroundCheckpoints).mockResolvedValue({checkpoints: [], local_models: []});
  await act(async () => root.render(<MemoryRouter initialEntries={["/runs?view=jobs"]}><I18nProvider><Runs /></I18nProvider></MemoryRouter>));
  const jobs = container.querySelector<HTMLButtonElement>("#runs-tab-jobs")!;
  jobs.focus();
  await act(async () => jobs.dispatchEvent(new KeyboardEvent("keydown", {bubbles:true, key:"ArrowRight"})));
  expect(container.querySelector("#runs-tab-saved")?.getAttribute("aria-selected")).toBe("true");
  expect(container.querySelector<HTMLElement>("#runs-panel-jobs")?.hidden).toBe(true);
  const search = container.querySelector<HTMLInputElement>(".runs-search input")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(search, "no match");
    search.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(container.querySelector("#runs-panel-saved .run-list-row")).toBeNull();
});
