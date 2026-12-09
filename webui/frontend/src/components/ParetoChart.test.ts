import { expect, it } from "vitest";
import { paretoBounds } from "./ParetoChart";
it("keeps bounded probabilities inside 0–100% for adaptive and full scales", () => {
  for (const values of [[0, 1], [.95, .99], [1, 1], [0, 0], [.1, .2]]) {
    const bounds = paretoBounds(values, false);
    expect(bounds[0]).toBeGreaterThanOrEqual(0); expect(bounds[1]).toBeLessThanOrEqual(1); expect(bounds[1]).toBeGreaterThan(bounds[0]);
    expect(paretoBounds(values, true)).toEqual([0, 1]);
  }
});
it("preserves actual scalar ranges, negative deltas, and legitimate retention ratios above one", () => {
  expect(paretoBounds([2.3, 3.7], false, "nll")[1]).toBeGreaterThanOrEqual(3.7);
  expect(paretoBounds([-2, .3], false, "score")[0]).toBeLessThanOrEqual(-2);
  expect(paretoBounds([.8, 1.2], false)[1]).toBeGreaterThanOrEqual(1.2);
});
