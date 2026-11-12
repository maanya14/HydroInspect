import React from 'react';

interface LineChartProps {
  data: number[];
  labels: number[];
  color: string;       // hex color, e.g. "#0ea5e9"
  title: string;
  formatValue?: (v: number) => string;
}

/**
 * Lightweight SVG line chart – no external charting library needed.
 * Renders epoch-wise metric curves for the Classification Training History section.
 */
export const LineChart: React.FC<LineChartProps> = ({
  data,
  labels,
  color,
  title,
  formatValue = (v) => v.toFixed(2),
}) => {
  if (data.length === 0) return null;

  const W = 400;
  const H = 180;
  const PAD_L = 48;
  const PAD_R = 12;
  const PAD_T = 16;
  const PAD_B = 30;

  const chartW = W - PAD_L - PAD_R;
  const chartH = H - PAD_T - PAD_B;

  const maxY = Math.max(...data);
  const minY = Math.min(...data);
  const rangeY = maxY - minY || 1;

  const xScale = (i: number) => PAD_L + (i / (data.length - 1 || 1)) * chartW;
  const yScale = (v: number) => PAD_T + ((maxY - v) / rangeY) * chartH;

  const polyline = data.map((v, i) => `${xScale(i)},${yScale(v)}`).join(' ');

  // Y-axis tick count
  const yTicks = 5;
  const yTickStep = rangeY / (yTicks - 1);

  // X-axis: show ~6 evenly spaced epoch labels
  const xTickCount = Math.min(6, labels.length);
  const xTickStep = Math.max(1, Math.floor((labels.length - 1) / (xTickCount - 1)));

  const [hovered, setHovered] = React.useState<number | null>(null);

  return (
    <div className="space-y-1">
      <h4 className="text-xs font-semibold text-slate-700">{title}</h4>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto"
        onMouseLeave={() => setHovered(null)}
      >
        {/* Grid lines */}
        {Array.from({ length: yTicks }).map((_, i) => {
          const val = minY + yTickStep * i;
          const y = yScale(val);
          return (
            <g key={`yg-${i}`}>
              <line x1={PAD_L} y1={y} x2={W - PAD_R} y2={y} stroke="#e2e8f0" strokeWidth={0.5} />
              <text x={PAD_L - 4} y={y + 3} textAnchor="end" className="fill-slate-400" fontSize={9}>
                {formatValue(val)}
              </text>
            </g>
          );
        })}

        {/* X-axis labels */}
        {labels.map((lbl, i) => {
          if (i % xTickStep !== 0 && i !== labels.length - 1) return null;
          return (
            <text key={`xl-${i}`} x={xScale(i)} y={H - 6} textAnchor="middle" className="fill-slate-400" fontSize={9}>
              {lbl}
            </text>
          );
        })}

        {/* Axis label */}
        <text x={W / 2} y={H} textAnchor="middle" className="fill-slate-400" fontSize={8}>
          Epoch
        </text>

        {/* Area fill */}
        <polygon
          points={`${xScale(0)},${yScale(minY)} ${polyline} ${xScale(data.length - 1)},${yScale(minY)}`}
          fill={color}
          fillOpacity={0.08}
        />

        {/* Line */}
        <polyline points={polyline} fill="none" stroke={color} strokeWidth={1.8} strokeLinejoin="round" />

        {/* Hover hitboxes & dots */}
        {data.map((v, i) => (
          <g key={`dot-${i}`} onMouseEnter={() => setHovered(i)}>
            <rect
              x={xScale(i) - chartW / data.length / 2}
              y={PAD_T}
              width={chartW / data.length}
              height={chartH}
              fill="transparent"
            />
            <circle cx={xScale(i)} cy={yScale(v)} r={hovered === i ? 3.5 : 1.8} fill={color} />
          </g>
        ))}

        {/* Tooltip */}
        {hovered !== null && (
          <g>
            <rect
              x={xScale(hovered) - 30}
              y={yScale(data[hovered]) - 22}
              width={60}
              height={18}
              rx={3}
              fill="#1e293b"
              fillOpacity={0.9}
            />
            <text
              x={xScale(hovered)}
              y={yScale(data[hovered]) - 10}
              textAnchor="middle"
              fill="white"
              fontSize={9}
              fontWeight={600}
            >
              E{labels[hovered]}: {formatValue(data[hovered])}
            </text>
          </g>
        )}
      </svg>
    </div>
  );
};
