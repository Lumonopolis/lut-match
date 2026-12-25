import { useEffect, useRef } from 'react';
import { isIdentityTrim, oklabToLinearRgb, linearToSrgb, type ColoristTrim } from 'lut-match-core';
import { ResetIcon } from './Icons';

interface TrimPanelProps {
  trim: ColoristTrim;
  onChange: (next: ColoristTrim) => void;
  onReset: () => void;
}

const MAX_WHEEL_RADIUS = 0.10;

interface ColorWheelProps {
  label: string;
  value: [number, number];
  onChange: (val: [number, number]) => void;
}

function ColorWheel({ label, value, onChange }: ColorWheelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const size = 96;
    if (canvas.width !== size || canvas.height !== size) {
      canvas.width = size;
      canvas.height = size;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(size, size);
    const buf = img.data;
    const cx = size * 0.5;
    const cy = size * 0.5;
    const rad = size * 0.46;
    const rgb: [number, number, number] = [0, 0, 0];

    for (let y = 0; y < size; y++) {
      const dy = (cy - y) / rad;
      for (let x = 0; x < size; x++) {
        const dx = (x - cx) / rad;
        const r = Math.hypot(dx, dy);
        const p = (y * size + x) * 4;
        if (r > 1.0) {
          buf[p + 3] = 0;
          continue;
        }
        // Subtle neutral-anchored OKLab color disc
        const a = dx * 0.14;
        const b = dy * 0.14;
        oklabToLinearRgb(0.56 - 0.12 * r * r, a, b, rgb);
        const edgeAlpha = r > 0.94 ? Math.max(0, (1.0 - r) / 0.06) : 1.0;
        buf[p] = Math.round(linearToSrgb(rgb[0]) * 255);
        buf[p + 1] = Math.round(linearToSrgb(rgb[1]) * 255);
        buf[p + 2] = Math.round(linearToSrgb(rgb[2]) * 255);
        buf[p + 3] = Math.round(edgeAlpha * 225);
      }
    }
    ctx.putImageData(img, 0, 0);

    // Subtle crosshair & ring
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.24)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, rad - 0.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - rad * 0.85, cy);
    ctx.lineTo(cx + rad * 0.85, cy);
    ctx.moveTo(cx, cy - rad * 0.85);
    ctx.lineTo(cx, cy + rad * 0.85);
    ctx.stroke();
  }, []);

  const updateFromPointer = (clientX: number, clientY: number, el: HTMLDivElement) => {
    const rect = el.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const rad = Math.min(rect.width, rect.height) * 0.46;
    if (rad <= 1) return;
    let dx = (clientX - cx) / rad;
    let dy = (cy - clientY) / rad;
    const dist = Math.hypot(dx, dy);
    if (dist > 1) {
      dx /= dist;
      dy /= dist;
    }
    const a = Number((dx * MAX_WHEEL_RADIUS).toFixed(4));
    const b = Number((dy * MAX_WHEEL_RADIUS).toFixed(4));
    onChange([a, b]);
  };

  const nx = Math.max(-1, Math.min(1, value[0] / MAX_WHEEL_RADIUS));
  const ny = Math.max(-1, Math.min(1, value[1] / MAX_WHEEL_RADIUS));
  const puckLeft = 50 + nx * 44;
  const puckTop = 50 - ny * 44;
  const active = Math.abs(value[0]) > 1e-4 || Math.abs(value[1]) > 1e-4;

  return (
    <div className="wheel-card">
      <div
        className={`wheel-disc ${active ? 'is-tinted' : ''}`}
        role="group"
        aria-label={`${label} color wheel`}
        tabIndex={0}
        title={`${label} tint (drag to tint, double-click to reset)`}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromPointer(e.clientX, e.clientY, e.currentTarget);
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current) return;
          updateFromPointer(e.clientX, e.clientY, e.currentTarget);
        }}
        onPointerUp={(e) => {
          draggingRef.current = false;
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            e.currentTarget.releasePointerCapture(e.pointerId);
          }
        }}
        onPointerCancel={() => {
          draggingRef.current = false;
        }}
        onDoubleClick={() => onChange([0, 0])}
        onKeyDown={(e) => {
          const step = e.shiftKey ? 0.015 : 0.005;
          if (e.key === 'ArrowLeft') {
            e.preventDefault();
            onChange([Math.max(-MAX_WHEEL_RADIUS, value[0] - step), value[1]]);
          } else if (e.key === 'ArrowRight') {
            e.preventDefault();
            onChange([Math.min(MAX_WHEEL_RADIUS, value[0] + step), value[1]]);
          } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            onChange([value[0], Math.min(MAX_WHEEL_RADIUS, value[1] + step)]);
          } else if (e.key === 'ArrowDown') {
            e.preventDefault();
            onChange([value[0], Math.max(-MAX_WHEEL_RADIUS, value[1] - step)]);
          } else if (e.key === 'Backspace' || e.key === '0') {
            e.preventDefault();
            onChange([0, 0]);
          }
        }}
      >
        <canvas ref={canvasRef} className="wheel-canvas" />
        <span
          className="wheel-puck"
          style={{ left: `${puckLeft}%`, top: `${puckTop}%` }}
          aria-hidden="true"
        />
      </div>
      <span className="wheel-label">{label}</span>
    </div>
  );
}

interface TrimSliderProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  bipolar?: boolean;
  tintTrack?: 'temp' | 'tint';
  format: (v: number) => string;
  onChange: (v: number) => void;
}

function TrimSlider({
  id,
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  bipolar,
  tintTrack,
  format,
  onChange,
}: TrimSliderProps) {
  const pct = ((value - min) / (max - min)) * 100;
  const zeroPct = ((0 - min) / (max - min)) * 100;
  const fillStyle = bipolar
    ? { left: `${Math.min(zeroPct, pct)}%`, width: `${Math.abs(pct - zeroPct)}%` }
    : { left: '0%', width: `${pct}%` };

  return (
    <div className="slider-row">
      <div className="slider-head">
        <label className="slider-label" htmlFor={id}>
          {label}
        </label>
        <span className="slider-value">{format(value)}</span>
      </div>
      <div className="range-wrap">
        <div
          className={`range-track ${tintTrack ? `range-track-${tintTrack}` : ''}`}
          aria-hidden="true"
        >
          {bipolar && <span className="range-center-tick" />}
          {!tintTrack && <span className="range-fill" style={fillStyle} />}
        </div>
        <input
          id={id}
          type="range"
          className="range-input"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          onDoubleClick={() => onChange(defaultValue)}
        />
      </div>
    </div>
  );
}

export function TrimPanel({ trim, onChange, onReset }: TrimPanelProps) {
  const dirty = !isIdentityTrim(trim);
  const update = (patch: Partial<ColoristTrim>) => onChange({ ...trim, ...patch });

  return (
    <div className="trim-panel">
      <div className="group-head">
        <span className="group-label">3-Way Wheels</span>
        <button
          type="button"
          className="text-btn"
          disabled={!dirty}
          aria-label="Reset colorist trim"
          onClick={onReset}
        >
          <ResetIcon size={12} />
          Reset
        </button>
      </div>

      <div className="wheels-row">
        <ColorWheel
          label="Shadows"
          value={trim.shadowTint ?? [0, 0]}
          onChange={(shadowTint) => update({ shadowTint })}
        />
        <ColorWheel
          label="Midtones"
          value={trim.midTint ?? [0, 0]}
          onChange={(midTint) => update({ midTint })}
        />
        <ColorWheel
          label="Highlights"
          value={trim.highTint ?? [0, 0]}
          onChange={(highTint) => update({ highTint })}
        />
      </div>

      <div className="trim-sliders">
        <TrimSlider
          id="trim-exposure"
          label="Exposure"
          value={trim.exposure ?? 0}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          bipolar
          format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(2)} EV`}
          onChange={(exposure) => update({ exposure })}
        />
        <TrimSlider
          id="trim-contrast"
          label="Contrast"
          value={trim.contrast ?? 0}
          min={-0.5}
          max={0.5}
          step={0.01}
          defaultValue={0}
          bipolar
          format={(v) => {
            const p = Math.round(v * 200);
            return p === 0 ? '0%' : `${p > 0 ? '+' : ''}${p}%`;
          }}
          onChange={(contrast) => update({ contrast })}
        />
        <TrimSlider
          id="trim-temp"
          label="Temp"
          value={trim.temp ?? 0}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          bipolar
          tintTrack="temp"
          format={(v) => {
            const p = Math.round(v * 100);
            return p === 0 ? '0' : `${p > 0 ? '+' : ''}${p}`;
          }}
          onChange={(temp) => update({ temp })}
        />
        <TrimSlider
          id="trim-tint"
          label="Tint"
          value={trim.tint ?? 0}
          min={-1}
          max={1}
          step={0.02}
          defaultValue={0}
          bipolar
          tintTrack="tint"
          format={(v) => {
            const p = Math.round(v * 100);
            return p === 0 ? '0' : `${p > 0 ? '+' : ''}${p}`;
          }}
          onChange={(tint) => update({ tint })}
        />
        <TrimSlider
          id="trim-sat"
          label="Saturation"
          value={trim.saturation ?? 1}
          min={0}
          max={2}
          step={0.02}
          defaultValue={1}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={(saturation) => update({ saturation })}
        />
        <TrimSlider
          id="trim-hue"
          label="Hue"
          value={trim.hueShiftDeg ?? 0}
          min={-30}
          max={30}
          step={0.5}
          defaultValue={0}
          bipolar
          format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}°`}
          onChange={(hueShiftDeg) => update({ hueShiftDeg })}
        />
      </div>
    </div>
  );
}
