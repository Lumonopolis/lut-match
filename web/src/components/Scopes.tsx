import { useCallback, useEffect, useRef, useState } from 'react';
import { evaluateLutPoint, type ImageDataLike, type Lut3D } from 'lut-match-core';
import { CloseIcon } from './Icons';

export type ScopeMode = 'vectorscope' | 'waveform' | 'parade' | 'cube3d';

interface ScopesProps {
  source: ImageDataLike;
  lut: Lut3D;
  comparingOriginal: boolean;
  mode: ScopeMode;
  onModeChange: (mode: ScopeMode) => void;
  onClose: () => void;
  inversionCount?: number;
}

const SAMPLE_W = 160;
const SAMPLE_H = 100;

function sampleGradedGrid(
  source: ImageDataLike,
  lut: Lut3D,
  skipLut: boolean
): Float32Array {
  const out = new Float32Array(SAMPLE_W * SAMPLE_H * 3);
  const srcW = source.width;
  const srcH = source.height;
  const data = source.data;
  const isFloat = data instanceof Float32Array;
  const rgb: [number, number, number] = [0, 0, 0];

  for (let y = 0; y < SAMPLE_H; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y / SAMPLE_H) * srcH));
    for (let x = 0; x < SAMPLE_W; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x / SAMPLE_W) * srcW));
      const sp = (sy * srcW + sx) * 4;
      const r = isFloat ? data[sp]! : data[sp]! / 255;
      const g = isFloat ? data[sp + 1]! : data[sp + 1]! / 255;
      const b = isFloat ? data[sp + 2]! : data[sp + 2]! / 255;

      const dp = (y * SAMPLE_W + x) * 3;
      if (skipLut) {
        out[dp] = r;
        out[dp + 1] = g;
        out[dp + 2] = b;
      } else {
        evaluateLutPoint(lut, r, g, b, rgb);
        out[dp] = rgb[0];
        out[dp + 1] = rgb[1];
        out[dp + 2] = rgb[2];
      }
    }
  }
  return out;
}

function drawVectorscope(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  pixels: Float32Array
): void {
  ctx.fillStyle = '#0d0e10';
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;
  const radius = Math.min(w, h) * 0.41;

  ctx.strokeStyle = 'rgba(180, 188, 200, 0.22)';
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75, 1.0]) {
    ctx.beginPath();
    ctx.arc(cx, cy, radius * frac, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(cx - radius, cy);
  ctx.lineTo(cx + radius, cy);
  ctx.moveTo(cx, cy - radius);
  ctx.lineTo(cx, cy + radius);
  ctx.stroke();

  const iRad = (123 * Math.PI) / 180;
  ctx.strokeStyle = 'rgba(232, 186, 138, 0.75)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(iRad) * radius, cy - Math.sin(iRad) * radius);
  ctx.stroke();
  ctx.setLineDash([]);

  const targets: [number, number, number, string][] = [
    [1, 0, 0, 'R'],
    [1, 1, 0, 'Yl'],
    [0, 1, 0, 'G'],
    [0, 1, 1, 'Cy'],
    [0, 0, 1, 'B'],
    [1, 0, 1, 'Mg'],
  ];
  ctx.font = '600 10.5px ui-monospace, monospace';
  ctx.fillStyle = 'rgba(209, 213, 219, 0.85)';
  ctx.strokeStyle = 'rgba(209, 213, 219, 0.55)';
  for (const [tr, tg, tb, label] of targets) {
    const cb = -0.168736 * tr - 0.331264 * tg + 0.5 * tb;
    const cr = 0.5 * tr - 0.418688 * tg - 0.081312 * tb;
    const px = cx + cb * 2 * radius * 0.86;
    const py = cy - cr * 2 * radius * 0.86;
    ctx.strokeRect(px - 3, py - 3, 6, 6);
    ctx.fillText(label, px + 5, py + 3.5);
  }

  const img = ctx.getImageData(0, 0, w, h);
  const buf = img.data;
  const total = SAMPLE_W * SAMPLE_H;
  for (let i = 0; i < total; i++) {
    const p = i * 3;
    const r = pixels[p]!;
    const g = pixels[p + 1]!;
    const b = pixels[p + 2]!;
    const cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 0.5 * r - 0.418688 * g - 0.081312 * b;
    const px = Math.round(cx + cb * 2 * radius * 0.86);
    const py = Math.round(cy - cr * 2 * radius * 0.86);
    if (px >= 1 && px < w - 1 && py >= 1 && py < h - 1) {
      const addR = Math.round(12 + r * 32);
      const addG = Math.round(12 + g * 32);
      const addB = Math.round(12 + b * 32);
      const idx = (py * w + px) * 4;
      buf[idx] = Math.min(255, buf[idx]! + addR);
      buf[idx + 1] = Math.min(255, buf[idx + 1]! + addG);
      buf[idx + 2] = Math.min(255, buf[idx + 2]! + addB);
      buf[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function drawWaveform(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  pixels: Float32Array
): void {
  ctx.fillStyle = '#0d0e10';
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = 'rgba(180, 188, 200, 0.2)';
  ctx.lineWidth = 1;
  for (const ire of [0.25, 0.5, 0.75]) {
    const y = Math.round(h - 8 - ire * (h - 16)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const img = ctx.getImageData(0, 0, w, h);
  const buf = img.data;
  const plotH = h - 16;

  for (let sy = 0; sy < SAMPLE_H; sy++) {
    for (let sx = 0; sx < SAMPLE_W; sx++) {
      const p = (sy * SAMPLE_W + sx) * 3;
      const r = pixels[p]!;
      const g = pixels[p + 1]!;
      const b = pixels[p + 2]!;
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const px = Math.min(w - 1, Math.floor((sx / SAMPLE_W) * w));
      const py = Math.max(0, Math.min(h - 1, Math.round(h - 8 - luma * plotH)));
      const idx = (py * w + px) * 4;
      buf[idx] = Math.min(255, buf[idx]! + 22);
      buf[idx + 1] = Math.min(255, buf[idx + 1]! + 26);
      buf[idx + 2] = Math.min(255, buf[idx + 2]! + 24);
      buf[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function drawParade(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  pixels: Float32Array
): void {
  ctx.fillStyle = '#0d0e10';
  ctx.fillRect(0, 0, w, h);

  const third = Math.floor(w / 3);
  ctx.strokeStyle = 'rgba(180, 188, 200, 0.2)';
  ctx.lineWidth = 1;
  for (const ire of [0.25, 0.5, 0.75]) {
    const y = Math.round(h - 8 - ire * (h - 16)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(third + 0.5, 0);
  ctx.lineTo(third + 0.5, h);
  ctx.moveTo(third * 2 + 0.5, 0);
  ctx.lineTo(third * 2 + 0.5, h);
  ctx.stroke();

  const img = ctx.getImageData(0, 0, w, h);
  const buf = img.data;
  const plotH = h - 16;

  for (let sy = 0; sy < SAMPLE_H; sy++) {
    for (let sx = 0; sx < SAMPLE_W; sx++) {
      const p = (sy * SAMPLE_W + sx) * 3;
      const localX = Math.min(third - 2, Math.floor((sx / SAMPLE_W) * (third - 2)));

      const pr = Math.max(0, Math.min(h - 1, Math.round(h - 8 - pixels[p]! * plotH)));
      const ir = (pr * w + localX) * 4;
      buf[ir] = Math.min(255, buf[ir]! + 46);
      buf[ir + 1] = Math.min(255, buf[ir + 1]! + 12);
      buf[ir + 2] = Math.min(255, buf[ir + 2]! + 12);
      buf[ir + 3] = 255;

      const pg = Math.max(0, Math.min(h - 1, Math.round(h - 8 - pixels[p + 1]! * plotH)));
      const ig = (pg * w + third + localX) * 4;
      buf[ig] = Math.min(255, buf[ig]! + 14);
      buf[ig + 1] = Math.min(255, buf[ig + 1]! + 46);
      buf[ig + 2] = Math.min(255, buf[ig + 2]! + 16);
      buf[ig + 3] = 255;

      const pb = Math.max(0, Math.min(h - 1, Math.round(h - 8 - pixels[p + 2]! * plotH)));
      const ib = (pb * w + third * 2 + localX) * 4;
      buf[ib] = Math.min(255, buf[ib]! + 14);
      buf[ib + 1] = Math.min(255, buf[ib + 1]! + 24);
      buf[ib + 2] = Math.min(255, buf[ib + 2]! + 48);
      buf[ib + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

interface Seg3D {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  z: number;
  r: number;
  g: number;
  b: number;
}

function drawLattice3D(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  lut: Lut3D,
  skipLut: boolean,
  yaw: number,
  pitch: number,
  inversionCount: number
): void {
  ctx.fillStyle = '#0d0e10';
  ctx.fillRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.52;
  const scale = Math.min(w, h) * 0.44;
  const cyaw = Math.cos(yaw);
  const syaw = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  const project = (r: number, g: number, b: number): [number, number, number] => {
    const x0 = r - 0.5;
    const y0 = g - 0.5;
    const z0 = b - 0.5;
    const x1 = x0 * cyaw - z0 * syaw;
    const z1 = x0 * syaw + z0 * cyaw;
    const y2 = y0 * cp - z1 * sp;
    const z2 = y0 * sp + z1 * cp;
    const persp = 2.6 / (2.6 - z2);
    return [cx + x1 * scale * persp, cy - y2 * scale * persp, z2];
  };

  // Ghost unit identity cube wireframe
  const corners: [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const pCorners = corners.map(([r, g, b]) => project(r, g, b));
  const cubeEdges: [number, number][] = [
    [0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
    [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7],
  ];
  ctx.strokeStyle = 'rgba(170, 180, 196, 0.22)';
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  for (const [i, j] of cubeEdges) {
    ctx.moveTo(pCorners[i]![0], pCorners[i]![1]);
    ctx.lineTo(pCorners[j]![0], pCorners[j]![1]);
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Sample warped 6x6x6 RGB lattice directly from the fitted LUT
  const N = 6;
  const invN = 1 / (N - 1);
  const pts = new Float32Array(N * N * N * 6); // [sx, sy, sz, rr, gg, bb]
  const tmp: [number, number, number] = [0, 0, 0];
  for (let b = 0; b < N; b++) {
    const fb = b * invN;
    for (let g = 0; g < N; g++) {
      const fg = g * invN;
      for (let r = 0; r < N; r++) {
        const fr = r * invN;
        let or = fr;
        let og = fg;
        let ob = fb;
        if (!skipLut) {
          evaluateLutPoint(lut, fr, fg, fb, tmp);
          or = tmp[0];
          og = tmp[1];
          ob = tmp[2];
        }
        const [sx, sy, sz] = project(or, og, ob);
        const off = ((b * N + g) * N + r) * 6;
        pts[off] = sx;
        pts[off + 1] = sy;
        pts[off + 2] = sz;
        pts[off + 3] = or;
        pts[off + 4] = og;
        pts[off + 5] = ob;
      }
    }
  }

  const segs: Seg3D[] = [];
  const pushEdge = (aOff: number, bOff: number) => {
    segs.push({
      x1: pts[aOff]!,
      y1: pts[aOff + 1]!,
      x2: pts[bOff]!,
      y2: pts[bOff + 1]!,
      z: 0.5 * (pts[aOff + 2]! + pts[bOff + 2]!),
      r: Math.round(0.5 * (pts[aOff + 3]! + pts[bOff + 3]!) * 255),
      g: Math.round(0.5 * (pts[aOff + 4]! + pts[bOff + 4]!) * 255),
      b: Math.round(0.5 * (pts[aOff + 5]! + pts[bOff + 5]!) * 255),
    });
  };

  for (let b = 0; b < N; b++) {
    for (let g = 0; g < N; g++) {
      for (let r = 0; r < N; r++) {
        const o0 = ((b * N + g) * N + r) * 6;
        if (r + 1 < N) pushEdge(o0, ((b * N + g) * N + (r + 1)) * 6);
        if (g + 1 < N) pushEdge(o0, ((b * N + (g + 1)) * N + r) * 6);
        if (b + 1 < N) pushEdge(o0, (((b + 1) * N + g) * N + r) * 6);
      }
    }
  }

  // Painter's depth sort (back-to-front)
  segs.sort((a, b) => a.z - b.z);
  ctx.lineWidth = 1.15;
  for (const s of segs) {
    const depthAlpha = Math.max(0.28, Math.min(0.95, 0.55 + s.z * 0.48));
    ctx.strokeStyle = `rgba(${s.r}, ${s.g}, ${s.b}, ${depthAlpha.toFixed(2)})`;
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y1);
    ctx.lineTo(s.x2, s.y2);
    ctx.stroke();
  }

  // Primary axis labels
  ctx.font = '600 10px ui-monospace, monospace';
  const labels: [number, string, string][] = [
    [1, 'R', '#f87171'],
    [2, 'G', '#4ade80'],
    [4, 'B', '#60a5fa'],
  ];
  for (const [idx, txt, col] of labels) {
    ctx.fillStyle = col;
    ctx.fillText(txt, pCorners[idx]![0] + 4, pCorners[idx]![1] + 3);
  }

  // Subtle status tag inside the 3D viewport
  ctx.font = '600 10px ui-monospace, monospace';
  ctx.fillStyle = inversionCount === 0 ? 'rgba(74, 222, 128, 0.9)' : 'rgba(251, 191, 36, 0.9)';
  const tag = `${lut.size}³ · ${inversionCount} inv`;
  const tw = ctx.measureText(tag).width;
  ctx.fillText(tag, w - tw - 8, h - 7);
}

export function Scopes({
  source,
  lut,
  comparingOriginal,
  mode,
  onModeChange,
  onClose,
  inversionCount = 0,
}: ScopesProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [orbit, setOrbit] = useState<{ yaw: number; pitch: number }>({
    yaw: -0.62,
    pitch: 0.42,
  });
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);

  const renderScope = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width || 276));
    const h = Math.max(130, Math.round(rect.height || 176));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (mode === 'cube3d') {
      drawLattice3D(ctx, w, h, lut, comparingOriginal, orbit.yaw, orbit.pitch, inversionCount);
      return;
    }

    const graded = sampleGradedGrid(source, lut, comparingOriginal);
    if (mode === 'vectorscope') {
      drawVectorscope(ctx, w, h, graded);
    } else if (mode === 'waveform') {
      drawWaveform(ctx, w, h, graded);
    } else {
      drawParade(ctx, w, h, graded);
    }
  }, [source, lut, comparingOriginal, mode, orbit, inversionCount]);

  useEffect(() => {
    renderScope();
  }, [renderScope]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => renderScope());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [renderScope]);

  const scopeTabs: readonly [ScopeMode, string][] = [
    ['vectorscope', 'Vector'],
    ['waveform', 'Luma'],
    ['parade', 'RGB'],
    ['cube3d', '3D Cube'],
  ];

  return (
    <section className="scopes-panel" aria-label="Color scopes">
      <div className="scopes-header">
        <div
          className="segmented segmented-fill"
          role="tablist"
          aria-label="Scope mode"
          onKeyDown={(e) => {
            if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
            e.preventDefault();
            const cur = scopeTabs.findIndex(([id]) => id === mode);
            const next =
              (cur + (e.key === 'ArrowRight' ? 1 : -1) + scopeTabs.length) % scopeTabs.length;
            const nextId = scopeTabs[next]![0];
            onModeChange(nextId);
            const btns = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
            btns[next]?.focus();
          }}
        >
          {scopeTabs.map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={mode === id}
              tabIndex={mode === id ? 0 : -1}
              className={`segmented-btn ${mode === id ? 'is-active' : ''}`}
              onClick={() => onModeChange(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="icon-btn icon-btn-sm"
          aria-label="Close scopes"
          onClick={onClose}
        >
          <CloseIcon size={14} />
        </button>
      </div>
      <div
        role="tabpanel"
        tabIndex={mode === 'cube3d' ? 0 : undefined}
        aria-label={mode === 'cube3d' ? 'Interactive 3D RGB LUT lattice (drag or arrow keys to orbit)' : `${mode} color scope`}
        className={`scope-canvas-wrap ${mode === 'cube3d' ? 'is-orbitable' : ''}`}
        onPointerDown={(e) => {
          if (mode !== 'cube3d') return;
          e.currentTarget.setPointerCapture(e.pointerId);
          dragRef.current = { x: e.clientX, y: e.clientY, yaw: orbit.yaw, pitch: orbit.pitch };
        }}
        onPointerMove={(e) => {
          if (!dragRef.current || mode !== 'cube3d') return;
          const dx = e.clientX - dragRef.current.x;
          const dy = e.clientY - dragRef.current.y;
          setOrbit({
            yaw: dragRef.current.yaw + dx * 0.012,
            pitch: Math.max(-1.25, Math.min(1.25, dragRef.current.pitch + dy * 0.012)),
          });
        }}
        onPointerUp={(e) => {
          dragRef.current = null;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
        onPointerCancel={() => {
          dragRef.current = null;
        }}
        onKeyDown={(e) => {
          if (mode !== 'cube3d') return;
          const step = e.shiftKey ? 0.25 : 0.1;
          if (e.key === 'ArrowLeft') {
            e.preventDefault();
            setOrbit((o) => ({ ...o, yaw: o.yaw - step }));
          } else if (e.key === 'ArrowRight') {
            e.preventDefault();
            setOrbit((o) => ({ ...o, yaw: o.yaw + step }));
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            setOrbit((o) => ({ ...o, pitch: Math.max(-1.25, o.pitch - step) }));
          } else if (e.key === 'ArrowDown') {
            e.preventDefault();
            setOrbit((o) => ({ ...o, pitch: Math.min(1.25, o.pitch + step) }));
          } else if (e.key === '0' || e.key === 'Backspace') {
            e.preventDefault();
            setOrbit({ yaw: -0.62, pitch: 0.42 });
          }
        }}
        onDoubleClick={() => {
          if (mode === 'cube3d') setOrbit({ yaw: -0.62, pitch: 0.42 });
        }}
      >
        <canvas
          ref={canvasRef}
          className="scope-canvas"
          aria-hidden="true"
        />
      </div>
    </section>
  );
}
