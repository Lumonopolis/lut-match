import { useLayoutEffect, useRef, useState } from 'react';
import {
  evaluateLutPoint,
  type ChartMatchModel,
  type ImageDataLike,
  type Lut3D,
} from 'lut-match-core';
import './controls.css';

export type ScopeMode = 'vectorscope' | 'waveform' | 'parade' | 'cube3d' | 'ciexy';

interface ScopesProps {
  source: ImageDataLike;
  lut: Lut3D;
  comparingOriginal: boolean;
  mode: ScopeMode;
  onModeChange: (mode: ScopeMode) => void;
  chartModel?: ChartMatchModel | null;
  activePatch?: number | null;
  fitting?: boolean;
  fitMs?: number | null;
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

const ink = '#ece8dc';
const rule = 'rgba(233,227,211,.2)';

function drawVectorscope(ctx: CanvasRenderingContext2D, w: number, h: number, pixels: Float32Array) {
  const cx = w / 2;
  const cy = h / 2;
  const radius = Math.min(w, h) * .41;
  ctx.strokeStyle = rule;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.moveTo(cx - radius, cy);
  ctx.lineTo(cx + radius, cy);
  ctx.moveTo(cx, cy - radius);
  ctx.lineTo(cx, cy + radius);
  ctx.stroke();

  const angle = 123 * Math.PI / 180;
  ctx.strokeStyle = 'rgba(236,232,220,.6)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + radius * Math.cos(angle), cy - radius * Math.sin(angle));
  ctx.stroke();
  ctx.setLineDash([]);

  const targets = [
    [1, 0, 0, 'R'], [1, 1, 0, 'Yl'], [0, 1, 0, 'G'],
    [0, 1, 1, 'Cy'], [0, 0, 1, 'B'], [1, 0, 1, 'Mg'],
  ] as const;
  const x = (r: number, g: number, b: number) => cx + radius * 1.72 * (-.168736 * r - .331264 * g + .5 * b);
  const y = (r: number, g: number, b: number) => cy - radius * 1.72 * (.5 * r - .418688 * g - .081312 * b);
  ctx.globalAlpha = .6;
  ctx.strokeStyle = ink;
  ctx.fillStyle = ink;
  for (const [r, g, b, label] of targets) {
    const px = x(r, g, b);
    const py = y(r, g, b);
    const theta = Math.atan2(py - cy, px - cx);
    ctx.strokeRect(px - 2.5, py - 2.5, 5, 5);
    ctx.fillText(label, cx + (radius + 10) * Math.cos(theta), cy + (radius + 10) * Math.sin(theta));
  }

  ctx.globalAlpha = .3;
  for (let i = 0; i < pixels.length; i += 3) {
    const r = pixels[i]!, g = pixels[i + 1]!, b = pixels[i + 2]!;
    ctx.fillRect(x(r, g, b) - .55, y(r, g, b) - .55, 1.1, 1.1);
  }
}

function drawWaveform(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  pixels: Float32Array,
  parade: boolean
) {
  const left = 31;
  const top = 24;
  const plotH = h - top - 18;
  const plotW = w - left - 14;
  const groups = parade ? 3 : 1;
  const width = plotW / groups;
  const step = width / SAMPLE_W;
  ctx.strokeStyle = rule;
  ctx.fillStyle = ink;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const y = top + plotH * (1 - i / 4);
    ctx.moveTo(left, y);
    ctx.lineTo(left + plotW, y);
    ctx.globalAlpha = .65;
    ctx.fillText(String(i * 25), 16, y);
  }
  for (let i = 0; i <= groups; i++) {
    const x = left + i * width;
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + plotH);
    if (parade && i < 3) ctx.fillText('RGB'[i]!, x + width / 2, 13);
  }
  ctx.globalAlpha = 1;
  ctx.stroke();
  ctx.globalAlpha = parade ? .23 : .32;
  for (let i = 0; i < pixels.length; i += 3) {
    const x = left + (i / 3 % SAMPLE_W) * step;
    for (let channel = 0; channel < groups; channel++) {
      const v = parade ? pixels[i + channel]! : .2126 * pixels[i]! + .7152 * pixels[i + 1]! + .0722 * pixels[i + 2]!;
      ctx.fillRect(x + channel * width, top + (1 - v) * plotH - .55, Math.max(.7, step), 1.1);
    }
  }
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
  pitch: number
): void {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const scale = Math.min(w, h) * 0.49;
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

  const corners: [number, number, number][] = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const pCorners = corners.map(([r, g, b]) => project(r, g, b));
  const cubeEdges: [number, number][] = [
    [0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
    [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7],
  ];
  ctx.strokeStyle = 'rgba(233,227,211,.4)';
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  for (const [i, j] of cubeEdges) {
    ctx.moveTo(pCorners[i]![0], pCorners[i]![1]);
    ctx.lineTo(pCorners[j]![0], pCorners[j]![1]);
  }
  ctx.stroke();
  ctx.setLineDash([]);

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

  segs.sort((a, b) => a.z - b.z);
  ctx.lineWidth = 1.15;
  for (const s of segs) {
    const depthAlpha = Math.max(0.34, Math.min(0.96, 0.62 + s.z * 0.52));
    ctx.strokeStyle = `rgba(${42 + s.r * .82},${40 + s.g * .82},${36 + s.b * .82},${depthAlpha})`;
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y1);
    ctx.lineTo(s.x2, s.y2);
    ctx.stroke();
  }

  for (const [index, label] of [[1, 'R'], [2, 'G'], [4, 'B']] as const) {
    const [x, y] = pCorners[index]!;
    ctx.fillStyle = ink;
    ctx.strokeStyle = '#040405';
    ctx.lineWidth = 2;
    const xLabel = x + Math.sign(x - cx) * 9;
    const yLabel = Math.max(10, Math.min(h - 10, y));
    ctx.strokeText(label, xLabel, yLabel);
    ctx.fillText(label, xLabel, yLabel);
  }
}

// CIE 1931 2-deg spectral locus horseshoe (380nm..700nm)
const CIE_LOCUS: readonly [number, number][] = [
  [0.1741, 0.0050], [0.1733, 0.0048], [0.1714, 0.0051], [0.1669, 0.0069],
  [0.1566, 0.0177], [0.1440, 0.0297], [0.1241, 0.0578], [0.0913, 0.1327],
  [0.0454, 0.2950], [0.0082, 0.5384], [0.0139, 0.7502], [0.0743, 0.8338],
  [0.1547, 0.8059], [0.2296, 0.7543], [0.3016, 0.6923], [0.3731, 0.6245],
  [0.4441, 0.5547], [0.5125, 0.4866], [0.5752, 0.4242], [0.6270, 0.3725],
  [0.6658, 0.3340], [0.6915, 0.3083], [0.7079, 0.2920], [0.7219, 0.2781],
  [0.7347, 0.2653],
];

function drawCieXy(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  model: ChartMatchModel | null | undefined,
  comparingOriginal: boolean,
  activePatch: number | null | undefined
): void {
  const padL = 26;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const scale = Math.min(plotW / 0.78, plotH / 0.88);
  const ox = padL + (plotW - 0.78 * scale) * 0.5;
  const oy = padT + (plotH + 0.88 * scale) * 0.5;
  const toX = (x: number) => ox + x * scale;
  const toY = (y: number) => oy - y * scale;

  // Faint CIE xy grid
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let g = 0; g <= 7; g++) {
    const gx = toX(g * 0.1);
    ctx.moveTo(gx, toY(0));
    ctx.lineTo(gx, toY(0.85));
  }
  for (let g = 0; g <= 8; g++) {
    const gy = toY(g * 0.1);
    ctx.moveTo(toX(0), gy);
    ctx.lineTo(toX(0.75), gy);
  }
  ctx.stroke();

  // Axis labels
  ctx.fillStyle = ink;
  ctx.globalAlpha = 0.55;
  for (const t of [0.2, 0.4, 0.6]) {
    ctx.fillText(t.toFixed(1), toX(t), toY(0) + 11);
    ctx.fillText(t.toFixed(1), toX(0) - 12, toY(t));
  }
  ctx.globalAlpha = 1;

  // Spectral locus horseshoe
  ctx.strokeStyle = 'rgba(236,232,220,.42)';
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  for (let i = 0; i < CIE_LOCUS.length; i++) {
    const [lx, ly] = CIE_LOCUS[i]!;
    if (i === 0) ctx.moveTo(toX(lx), toY(ly));
    else ctx.lineTo(toX(lx), toY(ly));
  }
  ctx.closePath();
  ctx.stroke();

  // Rec.709 / sRGB triangle
  ctx.strokeStyle = 'rgba(230,166,84,.52)';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(toX(0.64), toY(0.33));
  ctx.lineTo(toX(0.30), toY(0.60));
  ctx.lineTo(toX(0.15), toY(0.06));
  ctx.closePath();
  ctx.stroke();
  ctx.setLineDash([]);

  // D65 crosshair
  const dx = toX(0.3127);
  const dy = toY(0.329);
  ctx.strokeStyle = 'rgba(236,232,220,.55)';
  ctx.beginPath();
  ctx.moveTo(dx - 4, dy);
  ctx.lineTo(dx + 4, dy);
  ctx.moveTo(dx, dy - 4);
  ctx.lineTo(dx, dy + 4);
  ctx.stroke();

  if (!model) return;

  for (const p of model.patches) {
    const [tx, ty] = p.targetXy;
    const [sx, sy] = p.srcXy;
    const [cx, cy] = comparingOriginal ? p.srcXy : p.correctedXy;
    const isAct = activePatch === p.index;

    // Reference target ring
    ctx.strokeStyle = isAct ? '#ece8dc' : 'rgba(236,232,220,.45)';
    ctx.lineWidth = isAct ? 1.6 : 1;
    ctx.beginPath();
    ctx.arc(toX(tx), toY(ty), isAct ? 4.4 : 2.9, 0, Math.PI * 2);
    ctx.stroke();

    // Error vector from source -> active (calibrated or source)
    if (!comparingOriginal) {
      ctx.strokeStyle = isAct ? '#e6a654' : 'rgba(230,166,84,.48)';
      ctx.lineWidth = isAct ? 1.5 : 0.9;
      ctx.beginPath();
      ctx.moveTo(toX(sx), toY(sy));
      ctx.lineTo(toX(cx), toY(cy));
      ctx.stroke();
    }

    // Active patch dot filled with its perceptual swatch color
    const [dr, dg, db] = comparingOriginal ? p.srcDisplayRgb : p.correctedDisplayRgb;
    ctx.fillStyle = `rgb(${Math.round(dr * 255)},${Math.round(dg * 255)},${Math.round(db * 255)})`;
    ctx.beginPath();
    ctx.arc(toX(cx), toY(cy), isAct ? 3.2 : 2.1, 0, Math.PI * 2);
    ctx.fill();
  }
}

const baseModes: readonly [ScopeMode, string][] = [
  ['vectorscope', 'Vector'],
  ['waveform', 'Luma'],
  ['parade', 'RGB'],
  ['cube3d', '3D Cube'],
];
const chartModes: readonly [ScopeMode, string][] = [
  ['ciexy', 'CIE xy'],
  ['vectorscope', 'Vec'],
  ['waveform', 'Luma'],
  ['parade', 'RGB'],
  ['cube3d', '3D'],
];
const initialOrbit = { yaw: -.62, pitch: .42 };
const limitPitch = (n: number) => Math.min(1.25, Math.max(-1.25, n));

export function Scopes({
  source, lut, comparingOriginal, mode, onModeChange, chartModel, activePatch, fitting, fitMs, inversionCount = 0,
}: ScopesProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [orbit, setOrbit] = useState(initialOrbit);
  const drag = useRef({ x: 0, y: 0, ...initialOrbit });
  const [size, setSize] = useState({ w: 0, h: 0 });
  const modes = chartModel ? chartModes : baseModes;
  const effMode: ScopeMode = !chartModel && mode === 'ciexy' ? 'vectorscope' : mode;
  const cube = effMode === 'cube3d';
  const active = Math.max(0, modes.findIndex(([id]) => id === effMode));

  useLayoutEffect(() => {
    const canvas = canvasRef.current!;
    const measure = () => setSize({ w: canvas.clientWidth, h: canvas.clientHeight });
    const observer = new ResizeObserver(measure);
    observer.observe(canvas);
    measure();
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const { w, h } = size;
    if (!w || !h || fitting) return;
    const canvas = canvasRef.current!;
    const scale = Math.max(3, window.devicePixelRatio);
    if (canvas.width !== Math.round(scale * w) || canvas.height !== Math.round(scale * h)) {
      canvas.width = Math.round(scale * w);
      canvas.height = Math.round(scale * h);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.save();
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px B6M, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (effMode === 'ciexy') {
      drawCieXy(ctx, w, h, chartModel, comparingOriginal, activePatch);
    } else if (effMode === 'cube3d') {
      drawLattice3D(ctx, w, h, lut, comparingOriginal, orbit.yaw, orbit.pitch);
    } else {
      const pixels = sampleGradedGrid(source, lut, comparingOriginal);
      if (effMode === 'vectorscope') drawVectorscope(ctx, w, h, pixels);
      else drawWaveform(ctx, w, h, pixels, effMode === 'parade');
    }
    ctx.restore();
  }, [source, lut, comparingOriginal, effMode, chartModel, activePatch, orbit, size, fitting]);

  return (
    <section className="scopes-panel" aria-label="Color scopes">
      <div className={`scope-tabs${chartModel ? ' has-xy' : ''}`} role="group" aria-label="Scope mode" onKeyDown={(e) => {
        if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
        e.preventDefault();
        const index = (active + (e.key === 'ArrowRight' ? 1 : -1) + modes.length) % modes.length;
        onModeChange(modes[index]![0]);
        e.currentTarget.querySelectorAll('button')[index]?.focus();
      }}>
        {modes.map(([id, label]) => (
          <button type="button" key={id} className="leader" data-mode={id}
            aria-pressed={id === effMode} onClick={() => onModeChange(id)}>{label}</button>
        ))}
      </div>
      <div
        role={cube ? 'group' : 'img'}
        tabIndex={cube ? 0 : undefined}
        aria-busy={fitting}
        aria-label={cube ? 'Interactive 3D RGB LUT lattice (drag or arrow keys to orbit)' : `${modes[active]![1]} color scope`}
        className={`scope-canvas-wrap${cube ? ' is-orbitable' : ''}`}
        onPointerDown={(e) => {
          if (!cube || !e.isPrimary || e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, ...orbit };
        }}
        onPointerMove={(e) => {
          if (!cube || !e.isPrimary || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const rect = e.currentTarget.getBoundingClientRect();
          setOrbit({
            yaw: drag.current.yaw + (e.clientX - drag.current.x) / rect.width * 3.55,
            pitch: limitPitch(drag.current.pitch + (e.clientY - drag.current.y) / rect.height * 2.83),
          });
        }}
        onKeyDown={(e) => {
          if (!cube) return;
          const step = e.shiftKey ? .25 : .1;
          switch (e.key) {
            case 'ArrowLeft': setOrbit({ ...orbit, yaw: orbit.yaw - step }); break;
            case 'ArrowRight': setOrbit({ ...orbit, yaw: orbit.yaw + step }); break;
            case 'ArrowUp': setOrbit({ ...orbit, pitch: limitPitch(orbit.pitch - step) }); break;
            case 'ArrowDown': setOrbit({ ...orbit, pitch: limitPitch(orbit.pitch + step) }); break;
            case '0': case 'Backspace': setOrbit(initialOrbit); break;
            default: return;
          }
          e.preventDefault();
        }}
        onDoubleClick={() => { if (cube) setOrbit(initialOrbit); }}
      >
        <canvas ref={canvasRef} className="scope-canvas" aria-hidden="true" />
        {fitting && (
          <div className="academy-leader" aria-hidden="true">
            <div className="academy-sweep" />
            <span>3</span><span>2</span><span>1</span>
          </div>
        )}
      </div>
      <div className="scope-stats">
        <span
          title={
            chartModel
              ? `Scene-linear CCM + 6-vec tetra bijective (min det ${chartModel.tetraMinDet.toFixed(3)}, 0 foldings); baked ${lut.size}³ LUT crossings: ${inversionCount}`
              : undefined
          }
        >
          {chartModel
            ? (chartModel.srcIdt === 'srgb' || chartModel.srcIdt === 'rec709') &&
              (chartModel.dstSpace === 'srgb' || chartModel.dstSpace === 'rec709')
              ? `${lut.size}³ · ${inversionCount} inv · det ${chartModel.tetraMinDet.toFixed(2)}`
              : `${lut.size}³ · det ${chartModel.tetraMinDet.toFixed(2)} · 0 folds`
            : `${lut.size}³ · ${inversionCount} ${inversionCount === 1 ? 'inversion' : 'inversions'}`}
        </span>
        <span>{fitting ? 'fitting…' : fitMs != null && `fit ${Math.round(fitMs)} ms`}</span>
      </div>
    </section>
  );
}
