import { useEffect, useState } from "react";
import { api } from "../../api";
import { uiErrorMessage } from "../../i18n";
import type { Catalog, Demo, ResponseExample, Skill } from "../../types";

export function useWorkbenchData(language: "zh" | "en") {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [skills, setSkills] = useState<Skill[]>([]);
  const [responseExamples, setResponseExamples] = useState<ResponseExample[]>([]);
  const [providers, setProviders] = useState<
    Array<{ id: string; label: string; configured: boolean }>
  >([]);
  const [demos, setDemos] = useState<Demo[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [error, setError] = useState("");
  const [unavailable, setUnavailable] = useState<string[]>([]);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    setUnavailable([]);
    void Promise.all([api.catalog(), api.providers()]).then(([value, providerList]) => {
      if (!active) return;
      setCatalog(value);
      setProviders(providerList.providers);
    }).catch(cause => {
      if (active) setError(uiErrorMessage(cause, language));
    }).finally(() => { if (active) setLoading(false); });

    function optional<T>(name: string, request: Promise<T>, accept: (value: T) => void) {
      void request.then(value => { if (active) accept(value); }).catch(() => {
        if (active) setUnavailable(current => [...current, name]);
      });
    }
    optional("demos", api.demos(), value => setDemos(value.demos));
    optional("skills", api.skills(), value => setSkills(value.skills));
    optional("responseExamples", api.responseExamples(), value => setResponseExamples(value.examples));
    return () => { active = false; };
  }, [loadAttempt]);
  return { catalog, providers, demos, skills, responseExamples, loading, setLoadAttempt, error, setError, unavailable };
}
