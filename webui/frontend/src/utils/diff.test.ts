import { expect, it } from "vitest";
import { diffTokens, safeCaseImage } from "./diff";
it.each([["Paris is old.", "Rome is new."], ["北京是首都。", "南京是古都。"], ["Qwen 2 中文\n", "Qwen 3 中文\n"], ["", "new"], ["old", ""], ["same", "same"]])("preserves both inputs exactly: %s", (before, after) => {
  const tokens = diffTokens(before, after);
  expect(tokens.filter(t => t.type !== "ins").map(t => t.text).join("")).toBe(before);
  expect(tokens.filter(t => t.type !== "del").map(t => t.text).join("")).toBe(after);
});
it("marks Chinese and English changes, not the shared context", () => {
  expect(diffTokens("首都是北京。", "首都是南京。")).toEqual([{ type: "equal", text: "首都是" }, { type: "del", text: "北" }, { type: "ins", text: "南" }, { type: "equal", text: "京。" }]);
  expect(diffTokens("It is Paris", "It is Rome").filter(t => t.type === "ins")[0].text).toBe("Rome");
});
it("bounds long-input work with a prefix/suffix fallback", () => {
  const before = "prefix " + "甲 ".repeat(1000) + " suffix", after = "prefix " + "乙 ".repeat(1000) + " suffix";
  const diff = diffTokens(before, after);
  expect(diff).toHaveLength(4);
  expect(diff[0].type).toBe("equal"); expect(diff[3].type).toBe("equal");
  expect(diff.filter(t => t.type !== "del").map(t => t.text).join("")).toBe(after);
});
it("only accepts local-origin paths and raster data URLs", () => {
  for (const url of ["/images/a.png", "data:image/png;base64,aGVsbG8="]) expect(safeCaseImage(url)).toBe(true);
  for (const url of ["//evil/a.png", "/\\evil/a.png", "/\t/evil/a.png", "/\r/evil/a.png", "https://evil/a.png", "javascript:alert(1)", "data:image/svg+xml;base64,abc", null]) expect(safeCaseImage(url)).toBe(false);
});
