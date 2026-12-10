import { useMemo, useState } from "react";
import { CartesianGrid, ReferenceArea, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { computeParetoFrontier, hasMetric, isMethod, type BenchmarkMetric, type BenchmarkRow } from "../data/benchmarks";
import { useI18n } from "../i18n";

export type ParetoMetric = Omit<BenchmarkMetric, "direction"> & { unit?: string; direction: "up" | "down" | "context" };
type Point = { x: number; y: number; method: string; role: string; frontier: boolean; color: string };
const colors = ["var(--accent)", "var(--retention)", "var(--coral)", "var(--info)", "var(--gold)", "var(--chart-pink)"];
/** Probability axes stop at 100%; scalar axes preserve their actual units and range. */
export function paretoBounds(values: number[], full: boolean, unit = "ratio"): [number, number] {
  const lo = Math.min(...values), hi = Math.max(...values);
  const probability = unit === "ratio" && lo >= 0 && hi <= 1;
  if (probability && full) return [0, 1];
  const span = hi - lo;
  const padding = probability ? Math.max(span * .15, .025) : Math.max(span * .15, Math.abs(hi) * .05, .01);
  const precision = probability ? 100 : 10 ** (1 - Math.floor(Math.log10(Math.max(span, Math.abs(hi), .01))));
  const lower = Math.floor((lo - padding) * precision) / precision;
  const upper = Math.ceil((hi + padding) * precision) / precision;
  return [full && lo >= 0 ? 0 : lo >= 0 ? Math.max(0, lower) : lower, probability ? Math.min(1, upper) : upper];
}
function valueLabel(value: number, unit = "ratio", ticks = false): string {
  if (unit === "ratio") return `${(value * 100).toFixed(ticks ? 0 : 2)}%`;
  const number = ticks ? Number(value.toPrecision(3)).toString() : Number(value.toFixed(3)).toString();
  return number + (unit === "seconds" ? " s" : unit === "multiplier" ? "×" : unit === "nll" ? " NLL" : ["score", "number", "count"].includes(unit) ? "" : ` ${unit}`);
}

export function ParetoChart({ rows, xMetric, yMetric, comparable = true }: {
  rows: BenchmarkRow[]; xMetric: ParetoMetric; yMetric: ParetoMetric; comparable?: boolean;
}) {
  const { language } = useI18n(), zh = language === "zh";
  const [full, setFull] = useState(false), [width, setWidth] = useState(700);
  const canRank = comparable && xMetric.direction !== "context" && yMetric.direction !== "context";
  const frontier = useMemo(() => new Set(canRank ? computeParetoFrontier(rows, xMetric as BenchmarkMetric, yMetric as BenchmarkMetric).map(row => row.method) : []), [rows, xMetric, yMetric, canRank]);
  const points: Point[] = rows.filter(row => hasMetric(row.metrics[xMetric.id]) && hasMetric(row.metrics[yMetric.id])).map((row, i) => ({
    x: row.metrics[xMetric.id]!, y: row.metrics[yMetric.id]!, method: row.method, role: row.role,
    frontier: frontier.has(row.method), color: isMethod(row) ? colors[i % colors.length] : "var(--text-muted)"
  }));
  if (!points.length) return <p>{zh ? "所选运行尚无这一对指标。" : "No paired measurements for the selected runs."}</p>;
  const xDomain = paretoBounds(points.map(p => p.x), full, xMetric.unit), yDomain = paretoBounds(points.map(p => p.y), full, yMetric.unit);
  const height = 370, margin = { top: 36, right: 30, bottom: 24, left: 4 }, yWidth = 54, xHeight = 48;
  const padding = { left: 10, right: 16, top: 14, bottom: 10 };
  const plotLeft = margin.left + yWidth + padding.left, plotRight = width - margin.right - padding.right;
  const plotTop = margin.top + padding.top, plotBottom = height - margin.bottom - xHeight - padding.bottom;
  const plotWidth = Math.max(60, plotRight - plotLeft), plotHeight = plotBottom - plotTop;
  const xUp = xMetric.direction === "up", yUp = yMetric.direction === "up";
  const idealText = zh ? "理想区域" : "Ideal region", idealWidth = zh ? 54 : 80;
  const projected = points.map(point => ({ ...point,
    px: plotLeft + (point.x - xDomain[0]) / (xDomain[1] - xDomain[0]) * plotWidth,
    py: plotTop + (yDomain[1] - point.y) / (yDomain[1] - yDomain[0]) * plotHeight,
    radius: point.frontier ? 13 : 9
  }));
  const overlapsMarker = (box: {x: number; y: number; w: number; h: number}) => projected.some(point =>
    box.x < point.px + point.radius && box.x + box.w > point.px - point.radius &&
    box.y < point.py + point.radius && box.y + box.h > point.py - point.radius);
  const regionLeft = xUp ? plotLeft + plotWidth * .58 : plotLeft;
  const regionRight = xUp ? plotRight : plotLeft + plotWidth * .42;
  const regionTop = yUp ? plotTop : plotTop + plotHeight * .6;
  const regionBottom = yUp ? plotTop + plotHeight * .4 : plotBottom;
  // Keep the ideal-region caption clear of markers, then reserve its box for labels.
  const idealBoxes = [
    {x: regionRight - idealWidth - 5, y: regionTop + 4, w: idealWidth, h: 18},
    {x: regionRight - idealWidth - 5, y: regionBottom - 22, w: idealWidth, h: 18},
    {x: regionLeft + 5, y: regionTop + 4, w: idealWidth, h: 18},
    {x: regionLeft + 5, y: regionBottom - 22, w: idealWidth, h: 18}
  ];
  if (!yUp) idealBoxes.reverse();
  const idealBox = idealBoxes.find(box => !overlapsMarker(box)) || idealBoxes[0];
  const labelBoxes: { x: number; y: number; w: number; h: number }[] = canRank ? [idealBox] : [];
  const labels = new Map<string, { dx: number; dy: number; anchor: "start" | "end"; text: string }>();
  for (const point of [...projected].sort((a, b) => a.y - b.y || a.x - b.x)) {
    const { px, py } = point;
    const maxChars = Math.max(8, Math.floor(plotWidth / 8));
    const text = point.method.length > maxChars ? point.method.slice(0, maxChars - 1) + "…" : point.method;
    const w = text.length * 7.7 + 4;
    let choice = { dx: Math.min(11, width - 8 - px - w), dy: py < plotTop + 24 ? 22 : -12, anchor: "start" as "start" | "end", text };
    outer: for (const dy of [-12, 19, -32, 39, -52, 59, -72, 79, -92, 99]) for (const dx of [13, -13, 60, -60]) {
      const anchor = dx > 0 ? "start" : "end";
      const box = { x: px + dx - (anchor === "end" ? w : 0), y: py + dy - 12, w, h: 17 };
      if (box.x < margin.left + yWidth || box.x + w > width - 8 || box.y < margin.top + 2 || box.y + box.h > height - xHeight - margin.bottom) continue;
      if (projected.some(other => box.x < other.px + other.radius && box.x + w > other.px - other.radius
        && box.y < other.py + other.radius && box.y + box.h > other.py - other.radius)) continue;
      if (labelBoxes.some(other => box.x < other.x + other.w + 4 && box.x + w + 4 > other.x && box.y < other.y + other.h + 2 && box.y + box.h + 2 > other.y)) continue;
      choice = { dx, dy, anchor, text }; labelBoxes.push(box); break outer;
    }
    labels.set(point.method, choice);
  }
  const shape = (props: unknown) => {
    const { cx, cy, payload: point } = props as { cx: number; cy: number; payload: Point };
    const label = labels.get(point.method)!;
    return <g>
      <title>{point.method}</title>
      {point.frontier && <circle cx={cx} cy={cy} r={9} fill="none" stroke={point.color} strokeWidth={1.5} />}
      <circle cx={cx} cy={cy} r={5} fill={isMethod(point as unknown as BenchmarkRow) ? point.color : "var(--surface)"} stroke={point.color} strokeWidth={2} />
      {(Math.abs(label.dy) > 20 || Math.abs(label.dx) > 20) && <line x1={cx} y1={cy} x2={cx + label.dx} y2={cy + label.dy - 4} stroke="var(--border-strong)" />}
      <text x={cx + label.dx} y={cy + label.dy} textAnchor={label.anchor} className="pareto-point-label">{label.text}</text>
    </g>;
  };
  const probabilityAxes = [xMetric, yMetric].every(metric => (metric.unit || "ratio") === "ratio") && points.every(point => point.x >= 0 && point.x <= 1 && point.y >= 0 && point.y <= 1);
  return <div className="pareto-view">
    <div className="pareto-controls"><p>{yMetric.direction === "context" ? "" : yMetric.direction === "up" ? "↑" : "↓"} {yMetric.label[language]} · {xMetric.direction === "context" ? "" : xUp ? "→" : "←"} {xMetric.label[language]}</p>
      <button type="button" className="scale-toggle" aria-pressed={full} onClick={() => setFull(!full)}>{full ? (probabilityAxes ? (zh ? "0–100% 全量程" : "0–100% scale") : (zh ? "从零显示" : "Include zero")) : (zh ? "自适应刻度" : "Adaptive scale")}</button>
    </div>
    <div className="pareto-plot" role="img" aria-label={`${xMetric.label[language]} × ${yMetric.label[language]}`}>
      <ResponsiveContainer width="100%" height={height} minWidth={0} onResize={w => setWidth(w)}>
        <ScatterChart margin={margin}>
          <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 4" />
          <XAxis type="number" dataKey="x" domain={xDomain} padding={{left: padding.left, right: padding.right}} tickFormatter={v => valueLabel(v, xMetric.unit, true)} height={xHeight} tick={{ fill: "var(--text-secondary)", fontSize: "var(--type-small)" }} tickLine={false} axisLine={{ stroke: "var(--border-strong)" }} label={{ value: xMetric.label[language] + (xMetric.direction === "context" ? "" : xUp ? " →" : " ←"), position: "bottom", offset: 0, fill: "var(--text-secondary)", fontSize: "var(--type-body)" }} />
          <YAxis type="number" dataKey="y" domain={yDomain} padding={{top: padding.top, bottom: padding.bottom}} tickFormatter={v => valueLabel(v, yMetric.unit, true)} width={yWidth} tick={{ fill: "var(--text-secondary)", fontSize: "var(--type-small)" }} tickLine={false} axisLine={false} />
          {canRank && <ReferenceArea x1={xUp ? xDomain[0] + (xDomain[1] - xDomain[0]) * .58 : xDomain[0]} x2={xUp ? xDomain[1] : xDomain[0] + (xDomain[1] - xDomain[0]) * .42}
            y1={yUp ? yDomain[0] + (yDomain[1] - yDomain[0]) * .6 : yDomain[0]}
            y2={yUp ? yDomain[1] : yDomain[0] + (yDomain[1] - yDomain[0]) * .4}
            fill="var(--retention)" fillOpacity={.06} strokeOpacity={0}
            label={() => <text x={idealBox.x + idealBox.w} y={idealBox.y + 13} textAnchor="end" fill="var(--retention)" fontSize="var(--type-small)">{idealText}</text>} />}
          <Tooltip cursor={{ strokeDasharray: "3 3" }} content={({ active, payload }) => {
            const point = payload?.[0]?.payload as Point | undefined;
            return active && point ? <div className="plot-tooltip"><strong>{point.method}</strong>
              <span>{point.role === "baseline" ? (zh ? "原始模型" : "Original model") : point.role === "reference" ? (zh ? "保留集参照" : "Retain reference") : (zh ? "更新方法" : "Update method")}</span>
              <p>{yMetric.label[language]}: {valueLabel(point.y, yMetric.unit)}</p><p>{xMetric.label[language]}: {valueLabel(point.x, xMetric.unit)}</p>
              {point.frontier && <b>{zh ? "Pareto 前沿" : "Pareto-optimal"}</b>}</div> : null;
          }} />
          {canRank && <Scatter data={points.filter(p => p.frontier).sort((a, b) => a.x - b.x)} line={{ stroke: "var(--accent)", strokeDasharray: "5 4", strokeWidth: 1.75 }} shape={() => <g />} isAnimationActive={false} tooltipType="none" />}
          <Scatter data={points} shape={shape} isAnimationActive={false} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
    <p className="pareto-key">{canRank ? (zh ? "空心点：原模型／参照 · 外圈与虚线：所选更新方法的 Pareto 前沿" : "Hollow points: original / reference · Rings and dashed line: Pareto frontier of selected update methods")
      : (zh ? "当前运行条件不完全一致：仅作客观坐标分布参考，不标排名。" : "Run conditions differ or are incomplete: coordinates are shown without ranking.")}</p>
    <ul className="visually-hidden">{points.map(point => <li key={point.method}>{point.method}: {yMetric.label[language]} {valueLabel(point.y, yMetric.unit)}; {xMetric.label[language]} {valueLabel(point.x, xMetric.unit)}{point.frontier ? (zh ? "，Pareto 前沿" : ", Pareto-optimal") : ""}</li>)}</ul>
  </div>;
}
