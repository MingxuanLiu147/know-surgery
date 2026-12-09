// A foreground refresh and its scheduled successor share one in-flight request.
// A null delay signals a terminal result. Visibility changes never restart it.
export function startVisiblePolling(load: () => Promise<number | null>) {
  let disposed = false;
  let pending = false;
  let complete = false;
  let timer: number | undefined;

  async function refresh() {
    window.clearTimeout(timer);
    if (disposed || pending || complete || document.hidden) return;
    pending = true;
    try {
      const next = await load();
      if (disposed) return;
      complete = next === null;
      if (next !== null && !document.hidden) timer = window.setTimeout(refresh, next);
    } finally {
      pending = false;
    }
  }

  function visibilityChanged() {
    window.clearTimeout(timer);
    if (!document.hidden) void refresh();
  }
  document.addEventListener("visibilitychange", visibilityChanged);
  void refresh();
  return {
    refresh,
    dispose() {
      disposed = true;
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", visibilityChanged);
    }
  };
}
