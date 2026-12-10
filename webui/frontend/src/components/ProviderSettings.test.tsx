// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { ProviderSettings } from "./ProviderSettings";
import { I18nProvider } from "../i18n";
import { api } from "../api";

vi.mock("../api", () => ({ api: { testProvider: vi.fn() } }));
(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT: boolean}).IS_REACT_ACT_ENVIRONMENT = true;

it.each([true, false])("uses only the provider ID and displays an actual probe result (%s)", async ok => {
  const host = document.createElement("div");
  const root = createRoot(host);
  vi.mocked(api.testProvider).mockResolvedValue({provider: "custom", model: "m", ok, error: ok ? null : "Provider returned HTTP 401.", latency_ms: 21});
  try {
    await act(async () => root.render(<I18nProvider><ProviderSettings providers={[{id:"custom", label:"On premises", configured:true, model:"m", base_url_host:"example.invalid"}]} language="en" tools={{all:12,bound:5}} external={19} /></I18nProvider>));
    expect(host.querySelector("details")!.open).toBe(false);
    expect(host.textContent).toContain("example.invalid");
    await act(async () => host.querySelector("button")!.click());
    expect(api.testProvider).toHaveBeenCalledWith("custom");
    expect(host.querySelector("output")!.textContent).toBe((ok ? "Connected" : "Provider returned HTTP 401.")+" · 21 ms");
  } finally { await act(async () => root.unmount()); }
});
