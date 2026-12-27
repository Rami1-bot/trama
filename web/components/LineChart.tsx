// Gráfico de líneas en SVG, sin dependencias. Eje X logarítmico (presupuesto de alertas).
type Series = { name: string; color: string; values: number[]; dashed?: boolean };

export default function LineChart({
  x,
  series,
  marker,
  yLabel,
  height = 260,
  legend = "left",
}: {
  x: number[];
  series: Series[];
  marker?: number;
  yLabel: string;
  height?: number;
  legend?: "left" | "right";
}) {
  const W = 640, H = height, L = 52, R = 16, T = 14, B = 40;
  const lx = x.map((v) => Math.log10(v));
  const x0 = Math.min(...lx), x1 = Math.max(...lx);
  const peak = Math.max(0.01, ...series.flatMap((s) => s.values));
  const yMax = Math.min(1, Math.ceil((peak * 1.05) / 0.05) * 0.05);
  const sx = (v: number) => L + ((Math.log10(v) - x0) / (x1 - x0)) * (W - L - R);
  const sy = (v: number) => T + (1 - v / yMax) * (H - T - B);
  const ticksY = [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);
  const ticksX = [50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000].filter(
    (t) => t >= x[0] && t <= x[x.length - 1],
  );
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={yLabel}>
      {ticksY.map((t) => (
        <g key={t}>
          <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} className="grid" />
          <text x={L - 6} y={sy(t) + 4} textAnchor="end" className="tick">
            {(t * 100).toFixed(t * 100 < 10 ? 1 : 0)}%
          </text>
        </g>
      ))}
      {ticksX.map((t) => (
        <text key={t} x={sx(t)} y={H - B + 16} textAnchor="middle" className="tick">
          {t >= 1000 ? `${t / 1000}k` : t}
        </text>
      ))}
      <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="axis">
        alertas revisadas (escala logarítmica)
      </text>
      {marker !== undefined && marker >= x[0] && marker <= x[x.length - 1] && (
        <line x1={sx(marker)} x2={sx(marker)} y1={T} y2={H - B} className="marker" />
      )}
      {series.map((s) => (
        <polyline
          key={s.name}
          fill="none"
          stroke={s.color}
          strokeWidth={2.2}
          strokeDasharray={s.dashed ? "5 4" : undefined}
          points={s.values.map((v, i) => `${sx(x[i])},${sy(v)}`).join(" ")}
        />
      ))}
      <g transform={`translate(${legend === "left" ? L + 8 : W - R - 180}, ${T + 4})`}>
        {series.map((s, i) => (
          <g key={s.name} transform={`translate(0, ${i * 16})`}>
            <line x1={0} x2={18} y1={6} y2={6} stroke={s.color} strokeWidth={2.2} strokeDasharray={s.dashed ? "5 4" : undefined} />
            <text x={24} y={10} className="legend">{s.name}</text>
          </g>
        ))}
      </g>
    </svg>
  );
}
