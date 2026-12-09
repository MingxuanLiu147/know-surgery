import { useMemo } from "react";
import { diffTokens } from "../utils/diff";

export function TextDiff({ before, after, side, enabled = true }: { before: string; after: string; side: "before" | "after"; enabled?: boolean }) {
  const tokens = useMemo(() => enabled ? diffTokens(before, after) : [], [before, after, enabled]);
  if (!enabled) return <>{side === "before" ? before : after}</>;
  return <>{tokens.filter(token => token.type !== (side === "before" ? "ins" : "del")).map((token, index) => token.type === "del"
    ? <del className="diff-del" key={index}>{token.text}</del> : token.type === "ins"
      ? <ins className="diff-ins" key={index}>{token.text}</ins> : <span key={index}>{token.text}</span>)}</>;
}
