import { useEffect, useRef, useState } from "react";
import { api } from "../../api";
import { uiErrorMessage } from "../../i18n";
import { starters, defaultIntents } from "./presets";
import type { useWorkbenchConfiguration } from "./useWorkbenchConfiguration";

export function useWorkbenchLifecycle(configuration: ReturnType<typeof useWorkbenchConfiguration>) {
  const {
    catalog, setError, language, operation, modality, intent, provider, setPlan,
    overridesDraft, composeSnapshot, setComposeSnapshot, reviewedConfigHash,
    setReviewedConfigHash, currentRun, setCurrentRun, setCodeTab, payload, applyConfiguration
  } = configuration;
  const activeRun = !!currentRun && ["queued", "running", "stopping"].includes(currentRun.status);
  useEffect(() => {
    if (!activeRun || !currentRun || typeof api.run !== "function") return;
    let disposed = false;
    let timer: number;
    const id = currentRun.id;
    const poll = async () => {
      try {
        const value = await api.run(id);
        if (!disposed) setCurrentRun(previous => previous?.id === id ? value : previous);
      } catch { /* The Runs page exposes connection errors; keep the last known status here. */ }
      finally { if (!disposed) timer = window.setTimeout(poll, 3000); }
    };
    timer = window.setTimeout(poll, 3000);
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [currentRun?.id, activeRun, setCurrentRun]);
  const [planning, setPlanning] = useState(false);
  const [composing, setComposing] = useState(false);
  const [running, setRunning] = useState(false);
  const mounted = useRef(true);
  const planSequence = useRef(0);
  const composeSequence = useRef(0);
  const runLock = useRef(false);
  const runRequest = useRef({ key: "", id: "" });
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);

  const payloadKey = JSON.stringify(payload);
  const composeResult =
    overridesDraft === null && composeSnapshot?.key === payloadKey ? composeSnapshot.result : null;
  const reviewConfirmed = !!composeResult?.preflight?.valid && reviewedConfigHash === composeResult.preflight.review_hash;
  const reviewedCommand = composeResult ? composeResult.command + (reviewConfirmed
    ? ` --reviewed-config ${reviewedConfigHash}` : " --preflight") : "";

  const latest = useRef({ payloadKey, intent, provider, language });
  latest.current = { payloadKey, intent, provider, language };
  const previousPayload = useRef(payloadKey);
  useEffect(() => {
    if (previousPayload.current !== payloadKey) {
      setComposeSnapshot(null);
      setReviewedConfigHash(null);
      setCurrentRun(null);
      previousPayload.current = payloadKey;
    }
  }, [payloadKey]);
  useEffect(() => { if (overridesDraft !== null) setReviewedConfigHash(null); }, [overridesDraft]);

  const generatePlan = async () => {
    const sequence = ++planSequence.current;
    const context = JSON.stringify(latest.current);
    setPlanning(true);
    setError("");
    try {
      const starter = modality === "text" && Object.values(defaultIntents).some((byOperation) => byOperation[operation] === intent)
        ? catalog?.recipes.find((item) => item.id === starters[operation].recipe && item.default_runnable)
        : undefined;
      const role = { unlearning: "forget", inject: "train", edit: "edit" }[operation];
      const value = await api.plan({
        intent, provider, language, modality,
        ...(starter ? {
          operation,
          model_id: starter.model,
          dataset_id: starter.datasets[role],
          methods: [starter.trainer.split("/").at(-1)!],
          num_cases: starters[operation].cases
        } : {})
      });
      if (!mounted.current || sequence !== planSequence.current || JSON.stringify(latest.current) !== context) return;
      setPlan(value);
      if (value.configuration) applyConfiguration(value.configuration);
      else setError(Object.values(value.configuration_errors || {}).join("\n") || (language === "zh" ? "该计划还需要补全配置。" : "Complete the configuration for this plan."));
    } catch (caught) {
      if (mounted.current && JSON.stringify(latest.current) === context) setError(uiErrorMessage(caught, language));
    } finally {
      if (mounted.current && sequence === planSequence.current) setPlanning(false);
    }
  };

  const compose = async () => {
    if (overridesDraft !== null) return;
    const sequence = ++composeSequence.current;
    setComposing(true);
    setComposeSnapshot(null);
    setReviewedConfigHash(null);
    setError("");
    try {
      const result = await api.compose(payload);
      if (!mounted.current || sequence !== composeSequence.current || latest.current.payloadKey !== payloadKey) return;
      setComposeSnapshot({ key: payloadKey, result });
      setCodeTab("command");
    } catch (caught) {
      if (mounted.current && latest.current.payloadKey === payloadKey) setError(uiErrorMessage(caught, language));
    } finally {
      if (mounted.current && sequence === composeSequence.current) setComposing(false);
    }
  };

  const run = async () => {
    if (!composeResult?.valid || !reviewConfirmed || composing || planning || runLock.current) return;
    runLock.current = true;
    if (runRequest.current.key !== payloadKey) {
      runRequest.current = { key: payloadKey, id: Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, "0")).join("") };
    }
    setRunning(true);
    setError("");
    try {
      const value = await api.startRun({ ...payload, request_id: runRequest.current.id, preview_hash: composeResult.preview_hash,
        reviewed_config_hash: reviewedConfigHash! });
      if (latest.current.payloadKey === payloadKey) setCurrentRun(value);
    } catch (caught) {
      setError(uiErrorMessage(caught, language));
    } finally {
      runLock.current = false;
      if (mounted.current) setRunning(false);
    }
  };

  return {
    planning, composing, running, composeResult, reviewConfirmed, reviewedCommand, generatePlan,
    compose, run
  };
}
