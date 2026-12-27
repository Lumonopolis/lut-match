import { useMemo, useRef } from 'react';
import {
  applyHomography,
  computeHomography,
  isConvexQuad,
  type ChartPatchAudit,
  type QuadCorners,
} from 'lut-match-core';

interface ChartOverlayProps {
  corners: QuadCorners;
  onChange: (next: QuadCorners) => void;
  patches?: readonly ChartPatchAudit[];
  activePatch?: number | null;
}

const UNIT_QUAD: QuadCorners = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
];

const HANDLE_LABELS = ['TL · Dark Skin', 'TR · Bluish Green', 'BR · Black', 'BL · White'] as const;
const HANDLE_TAGS = ['1', '6', '24', '19'] as const;

export function ChartOverlay({ corners, onChange, patches, activePatch }: ChartOverlayProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const dragIdxRef = useRef<number | null>(null);

  const cellPolys = useMemo(() => {
    let H: number[];
    try {
      H = computeHomography(UNIT_QUAD, corners);
    } catch {
      return [];
    }
    const polys: { index: number; points: string }[] = [];
    const m = 0.28;
    const hi = 0.72;
    let idx = 0;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 6; c++) {
        const p0 = applyHomography(H, (c + m) / 6, (r + m) / 4);
        const p1 = applyHomography(H, (c + hi) / 6, (r + m) / 4);
        const p2 = applyHomography(H, (c + hi) / 6, (r + hi) / 4);
        const p3 = applyHomography(H, (c + m) / 6, (r + hi) / 4);
        polys.push({
          index: idx,
          points: `${p0[0] * 100},${p0[1] * 100} ${p1[0] * 100},${p1[1] * 100} ${p2[0] * 100},${p2[1] * 100} ${p3[0] * 100},${p3[1] * 100}`,
        });
        idx++;
      }
    }
    return polys;
  }, [corners]);

  function updateCorner(idx: number, nx: number, ny: number) {
    const next: QuadCorners = [
      [...corners[0]],
      [...corners[1]],
      [...corners[2]],
      [...corners[3]],
    ];
    next[idx] = [Math.max(0.005, Math.min(0.995, nx)), Math.max(0.005, Math.min(0.995, ny))];
    if (!isConvexQuad(next, 0.004, 0.996)) return;
    onChange(next);
  }

  function pointerToNorm(e: React.PointerEvent): [number, number] | null {
    const el = rootRef.current;
    if (!el) return null;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  }

  const outlinePoints = corners.map(([x, y]) => `${x * 100},${y * 100}`).join(' ');

  return (
    <div ref={rootRef} className="chart-overlay" aria-label="ColorChecker 4-corner alignment grid">
      <svg className="chart-overlay-svg" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <polygon points={outlinePoints} className="chart-quad-outline" />
        {cellPolys.map(({ index, points }) => {
          const audit = patches?.[index];
          const clipped = Boolean(audit?.clipped);
          const highlighted = activePatch === index;
          return (
            <polygon
              key={index}
              points={points}
              className={
                highlighted
                  ? 'chart-cell-box is-active'
                  : clipped
                    ? 'chart-cell-box is-clipped'
                    : 'chart-cell-box'
              }
            />
          );
        })}
      </svg>

      {corners.map(([x, y], idx) => (
        <button
          key={idx}
          type="button"
          className="chart-handle"
          data-corner={idx}
          aria-label={`${HANDLE_LABELS[idx]} corner handle`}
          style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
          onPointerDown={(e) => {
            if (!e.isPrimary || e.button !== 0) return;
            e.stopPropagation();
            dragIdxRef.current = idx;
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (dragIdxRef.current !== idx || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
            e.stopPropagation();
            const pos = pointerToNorm(e);
            if (pos) updateCorner(idx, pos[0], pos[1]);
          }}
          onPointerUp={(e) => {
            if (dragIdxRef.current !== idx) return;
            e.stopPropagation();
            dragIdxRef.current = null;
            if (e.currentTarget.hasPointerCapture(e.pointerId)) {
              e.currentTarget.releasePointerCapture(e.pointerId);
            }
          }}
          onPointerCancel={() => {
            dragIdxRef.current = null;
          }}
          onClick={(e) => e.stopPropagation()}
          onKeyDown={(e) => {
            const step = e.shiftKey ? 0.02 : 0.005;
            if (e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); updateCorner(idx, x - step, y); }
            else if (e.key === 'ArrowRight') { e.preventDefault(); e.stopPropagation(); updateCorner(idx, x + step, y); }
            else if (e.key === 'ArrowUp') { e.preventDefault(); e.stopPropagation(); updateCorner(idx, x, y - step); }
            else if (e.key === 'ArrowDown') { e.preventDefault(); e.stopPropagation(); updateCorner(idx, x, y + step); }
          }}
        >
          <span className="chart-pin" aria-hidden="true">{HANDLE_TAGS[idx]}</span>
        </button>
      ))}
    </div>
  );
}
