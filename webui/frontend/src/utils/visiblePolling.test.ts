// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { startVisiblePolling } from "./visiblePolling";

afterEach(() => {vi.restoreAllMocks(); vi.useRealTimers();});

it("pauses while hidden, refreshes on return, coalesces concurrent refreshes and stops after disposal", async () => {
  vi.useFakeTimers();
  const visibility = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  let finish!: (delay: number) => void;
  const load = vi.fn(() => new Promise<number>(resolve => { finish = resolve; }));
  const poll = startVisiblePolling(load);
  expect(load).not.toHaveBeenCalled();
  visibility.mockReturnValue(false);
  document.dispatchEvent(new Event("visibilitychange"));
  void poll.refresh();
  await vi.advanceTimersByTimeAsync(12000);
  expect(load).toHaveBeenCalledTimes(1);
  finish(5000);
  await vi.advanceTimersByTimeAsync(1);
  visibility.mockReturnValue(true);
  document.dispatchEvent(new Event("visibilitychange"));
  await vi.advanceTimersByTimeAsync(30000);
  expect(load).toHaveBeenCalledTimes(1);
  visibility.mockReturnValue(false);
  document.dispatchEvent(new Event("visibilitychange"));
  expect(load).toHaveBeenCalledTimes(2);
  poll.dispose(); finish(5000);
  await vi.advanceTimersByTimeAsync(12000);
  expect(load).toHaveBeenCalledTimes(2);
});
