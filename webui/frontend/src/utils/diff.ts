export type DiffToken = { type: "equal" | "del" | "ins"; text: string };
const tokenize = (text: string): string[] => text.match(/\s+|[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]|[A-Za-z\u00c0-\u024f\u0370-\u052f0-9_]+|[^\s]/gu) || [];

/** Word/character LCS with bounded work; always preserves both original texts exactly. */
export function diffTokens(before: string, after: string): DiffToken[] {
  const a = tokenize(before), b = tokenize(after), result: DiffToken[] = [];
  const add = (type: DiffToken["type"], text: string) => {
    if (!text) return;
    const previous = result.at(-1);
    if (previous?.type === type) previous.text += text; else result.push({ type, text });
  };
  if (!a.length || !b.length) { add("del", before); add("ins", after); return result; }
  if (a.length * b.length > 200_000) {
    let start = 0, end = 0;
    while (start < Math.min(a.length, b.length) && a[start] === b[start]) start++;
    while (end < Math.min(a.length, b.length) - start && a[a.length - 1 - end] === b[b.length - 1 - end]) end++;
    add("equal", a.slice(0, start).join(""));
    add("del", a.slice(start, a.length - end).join(""));
    add("ins", b.slice(start, b.length - end).join(""));
    add("equal", a.slice(a.length - end).join(""));
    return result;
  }
  const width = b.length + 1, matrix = new Uint32Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--)
    matrix[i * width + j] = a[i] === b[j] ? matrix[(i + 1) * width + j + 1] + 1 : Math.max(matrix[(i + 1) * width + j], matrix[i * width + j + 1]);
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { add("equal", a[i++]); j++; }
    else if (i < a.length && (j === b.length || matrix[(i + 1) * width + j] >= matrix[i * width + j + 1])) add("del", a[i++]);
    else add("ins", b[j++]);
  }
  return result;
}

/** Only local-origin paths and explicitly supported raster data URLs may render. */
export function safeCaseImage(value: unknown): value is string {
  return typeof value === "string" && (/^\/(?![\/\\])[^\\\u0000-\u0020\u007f]*$/.test(value) || /^data:image\/(?:png|jpeg|jpg|webp|gif);base64,[a-zA-Z0-9+/=]+$/.test(value));
}
