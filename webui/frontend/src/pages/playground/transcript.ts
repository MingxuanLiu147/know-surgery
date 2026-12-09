import type { Language } from "../../i18n";
import type { PlaygroundRequest, PlaygroundResponse } from "../../types";

export interface Turn {
  prompt: string;
  expected?: string;
  request: PlaygroundRequest;
  result: PlaygroundResponse;
  source: { checkpoint: string; before: string; after: string; method: string };
}

export function turnMarkdown(turn: Turn, language: Language) {
  const zh = language === "zh";
  const {before, after} = turn.result;
  const stats = (output: typeof before) => `${output.tokens} tokens, ${output.latency_ms} ms (${output.finish_reason})`;
  return [
    `### ${zh ? "问题" : "Prompt"}\n${turn.prompt}`,
    ...(turn.expected ? [`${zh ? "参考答案" : "Reference"}: ${turn.expected}`] : []),
    `#### ${zh ? "手术前" : "Before"}\n${before.text}`,
    `#### ${zh ? "手术后" : "After"}\n${after.text}`,
    `${zh ? "模型" : "Models"}: ${JSON.stringify(turn.source)}`,
    `prompt_mode: ${turn.request.prompt_mode}`,
    `system_prompt: ${JSON.stringify(turn.request.system_prompt)}`,
    `${zh ? "生成参数" : "Decoding"}: ${JSON.stringify(turn.result.decoding)}`,
    `${zh ? "手术前" : "Before"}: ${stats(before)}\n${zh ? "手术后" : "After"}: ${stats(after)}`
  ].join("\n\n") + "\n";
}

export function transcriptMarkdown(turns: Turn[], language: Language) {
  const zh = language === "zh";
  const source = turns[0]?.source;
  return [
    `# Know-Surgery · ${zh ? "手术前后对比" : "Before / After"}`,
    `${zh ? "检查点" : "Checkpoint"}: ${source?.checkpoint}`,
    `${zh ? "手术前" : "Before"}: ${source?.before}`,
    `${zh ? "手术后" : "After"}: ${source?.after}`,
    `${zh ? "方法" : "Method"}: ${source?.method}`,
    zh ? "共享对话上下文：原始模型的回答" : "Shared chat context: before-model replies",
    turns.map(turn => turnMarkdown(turn, language)).join("\n---\n\n")
  ].join("\n\n");
}
