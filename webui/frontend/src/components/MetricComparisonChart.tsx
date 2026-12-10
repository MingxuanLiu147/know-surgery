import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { useI18n } from "../i18n";

export interface ChartSeries {
  id: string;
  label: string;
  shortLabel: string;
}

export interface ChartMeasure {
  id: string;
  label: string;
  values: (number | null)[];
  description?: string;
  bestIds?: string[];
  direction?: "up" | "down";
}

const palette = ["var(--plot-teal)", "var(--plot-orange)", "var(--plot-blue)"];
const percent = (value: number) => `${(value * 100).toFixed(2)}%`;

export function MetricComparisonChart({ series, measures, differences = false }: {
  series: ChartSeries[];
  measures: ChartMeasure[];
  differences?: boolean;
}) {
  const { language } = useI18n();
  const zh = language === "zh";
  const maximum = Math.max(1, ...measures.flatMap(measure => measure.values.map(value => value ?? 0)));
  const limit = Math.ceil(maximum * 4) / 4;
  const showDifferences = differences && series.length === 2;
  return <div className="metric-comparison">
    <div className="plot-key">
      <ul aria-label={zh ? "图例" : "Series"}>
        {series.map((item, i) => <li key={item.id}><i aria-hidden="true" style={{ backgroundColor: palette[i] }} />{item.label}</li>)}
      </ul>
      {showDifferences && <span className="plot-delta-key">{zh ? "差值" : "Difference"} · {series[1].shortLabel} − {series[0].shortLabel}</span>}
    </div>
    <div className="metric-facets">
      {measures.map(measure => {
        const data = series.map((item, i) => ({
          id: item.id, shortLabel: item.shortLabel, value: measure.values[i], display: measure.values[i] == null ? "—" : percent(measure.values[i]!)
        }));
        const [first, second] = measure.values;
        const delta = showDifferences && first != null && second != null ? (second - first) * 100 : null;
        return <figure className="metric-facet" key={measure.id} data-metric={measure.id} aria-label={measure.label}>
          <figcaption><span>{measure.label}</span>{measure.direction && <small title={measure.direction === "up" ? (zh ? "越高越好" : "Higher is better") : (zh ? "越低越好" : "Lower is better")}>{measure.direction === "up" ? "↑" : "↓"}</small>}</figcaption>
          <div className="facet-bars" aria-hidden="true">
            <ResponsiveContainer width="100%" height="100%" minWidth={0}>
              <BarChart data={data} margin={{ top: 22, right: 4, bottom: 1, left: 0 }} accessibilityLayer={false}>
                <CartesianGrid vertical={false} stroke="var(--border-subtle)" strokeDasharray="3 4" />
                <XAxis dataKey="shortLabel" interval={0} tickLine={false} axisLine={{ stroke: "var(--border-strong)" }}
                  tick={{ fill: "var(--text-secondary)", fontSize: "var(--type-small)" }} height={24} />
                <YAxis domain={[0, limit]} ticks={[0, limit / 2, limit]} tickFormatter={v => `${Math.round(v * 100)}`}
                  width={27} tickSize={0} tickMargin={5} axisLine={false} tickLine={false} tick={{ fill: "var(--text-muted)", fontSize: "var(--type-small)" }} />
                <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={46} isAnimationActive={false}>
                  {data.map((item, i) => <Cell key={item.id} fill={palette[i]} />)}
                  <LabelList dataKey="display" position="top" offset={6} className="facet-number" />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <ul className="visually-hidden">{data.map((d, i) => <li key={d.id}>{series[i].label}: {d.display}</li>)}</ul>
          {data.some(item => item.value == null) && <p>{zh ? "无数据" : "Unavailable"} · {data.filter(item => item.value == null).map(item => item.shortLabel).join(", ")}</p>}
          {!!measure.bestIds?.length && <p className="facet-best"><span className="best-badge">{zh ? "最优" : "Best"}</span> <strong>{measure.bestIds.join(" · ")}</strong></p>}
          {delta != null && <span className="facet-difference"><span aria-hidden="true">Δ</span> {Math.abs(delta) < .005 ? "" : delta < 0 ? "−" : "+"}{Math.abs(delta).toFixed(2)} {zh ? "个百分点" : "pp"}</span>}
          {measure.description && <p>{measure.description}</p>}
        </figure>;
      })}
    </div>
  </div>;
}
