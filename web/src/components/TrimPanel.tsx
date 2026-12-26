import { useId, type PointerEvent } from 'react';
import { isIdentityTrim, type ColoristTrim } from 'lut-match-core';
import './controls.css';

const maxTint = 0.10;
const ring = Array.from({ length: 60 }, (_, i) => (
  <path key={i} d="M 93 50 H 97" transform={`rotate(${-i * 6} 50 50)`}
    stroke={`oklch(70% .145 ${i * 6})`} strokeWidth="3.2" />
));

interface TrackballProps {
  label: string;
  value: [number, number];
  onChange: (v: [number, number]) => void;
}

function Trackball({ label, value: [a, b], onChange }: TrackballProps) {
  const gradient = useId();
  const reset = () => onChange([0, 0]);
  const point = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - .5;
    const y = .5 - (e.clientY - r.top) / r.height;
    const scale = maxTint / Math.max(.46, Math.hypot(x, y));
    onChange([Number((x * scale).toFixed(4)), Number((y * scale).toFixed(4))]);
  };
  const nudge = (value: number) => Number(Math.min(maxTint, Math.max(-maxTint, value)).toFixed(4));
  const radius = 31 / Math.max(maxTint, Math.hypot(a, b));
  return (
    <div className="trackball">
      <div
        className="wheel-disc" data-wheel={label.toLowerCase()} role="group" tabIndex={0}
        aria-label={`${label} color wheel`}
        aria-description={`OKLab a ${a}, b ${b}. Drag or use arrow keys. Double-click or press zero to reset.`}
        title={`${label} tint (drag or use arrows, double-click to reset)`}
        onPointerDown={(e) => {
          if (!e.isPrimary || e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          point(e);
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) point(e);
        }}
        onDoubleClick={reset}
        onKeyDown={(e) => {
          const step = e.shiftKey ? .015 : .005;
          switch (e.key) {
            case 'ArrowLeft': onChange([nudge(a - step), b]); break;
            case 'ArrowRight': onChange([nudge(a + step), b]); break;
            case 'ArrowUp': onChange([a, nudge(b + step)]); break;
            case 'ArrowDown': onChange([a, nudge(b - step)]); break;
            case '0': case 'Backspace': reset(); break;
            default: return;
          }
          e.preventDefault();
        }}
      >
        <svg aria-hidden="true" viewBox="0 0 100 100">
          <defs>
            <radialGradient id={gradient} cx=".38" cy=".32" r=".7">
              <stop stopColor="#4a4c52" />
              <stop offset=".5" stopColor="#1c1d21" />
              <stop offset="1" stopColor="#08090a" />
            </radialGradient>
          </defs>
          {ring}
          <circle cx="50" cy="50" r="39" fill="#0b0c0e" />
          <circle cx="50" cy="50" r="36" fill={`url(#${gradient})`} />
          <path d="M32 30 A25 25 0 0 1 52 24" stroke="white" opacity=".35" strokeWidth="3" fill="none" strokeLinecap="round" />
          <path d="M45 50h10M50 45v10" stroke="var(--print)" opacity=".4" />
          <circle className="wheel-puck" cx={50 + a * radius} cy={50 - b * radius} r="4.1" fill="var(--leader-w)" />
        </svg>
      </div>
      <span>{label}</span>
    </div>
  );
}

type TabletKind = 'grey' | 'temp' | 'tint' | 'sat' | 'hue';

function stepColors(kind: TabletKind) {
  return Array.from({ length: 21 }, (_, i) => {
    const u = i / 20;
    const v = 18 + 11 * i;
    const chroma = Math.abs(u - .5) * .29;
    switch (kind) {
      case 'temp': return `oklch(70% ${chroma} ${u < .5 ? 250 : 70})`;
      case 'tint': return `oklch(70% ${chroma} ${u < .5 ? 145 : 335})`;
      case 'sat': return `hsl(20 ${70 * u}% 55%)`;
      case 'hue': return `hsl(${360 * u} 50% 52%)`;
      case 'grey': return `rgb(${v} ${v} ${v - 4})`;
    }
  }).map((background, i) => <i key={i} style={{ background }} />);
}

const tablets = {
  grey: stepColors('grey'), temp: stepColors('temp'), tint: stepColors('tint'),
  sat: stepColors('sat'), hue: stepColors('hue'),
};

interface StepTabletProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  kind?: TabletKind;
  bipolar?: boolean;
  format: (v: number) => string;
  onChange: (v: number) => void;
}

export function StepTablet({
  id, label, value, min, max, step, defaultValue, kind = 'grey', format, onChange,
}: StepTabletProps) {
  const set = (v: number) => {
    const next = min + Math.round((v - min) / step) * step;
    const rounded = Number(Math.max(min, Math.min(max, next)).toFixed(6));
    if (rounded !== value) onChange(rounded);
  };
  const point = (e: PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    set(min + (max - min) * (e.clientX - r.left) / r.width);
  };
  return (
    <div
      className="step-tablet" id={id} role="slider" tabIndex={0}
      aria-labelledby={`${id}-name`} aria-valuemin={min} aria-valuemax={max}
      aria-valuenow={value} aria-valuetext={format(value)}
      title={`${label} (double-click to reset)`}
      onPointerDown={(e) => {
        if (!e.isPrimary || e.button !== 0) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        if (e.pointerType !== 'touch') point(e);
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) point(e);
      }}
      onPointerUp={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) point(e);
      }}
      onDoubleClick={() => set(defaultValue)}
      onKeyDown={(e) => {
        switch (e.key) {
          case 'Home': set(min); break;
          case 'End': set(max); break;
          case 'PageUp': set(value + 10 * step); break;
          case 'PageDown': set(value - 10 * step); break;
          case 'ArrowRight': case 'ArrowUp': set(value + step); break;
          case 'ArrowLeft': case 'ArrowDown': set(value - step); break;
          case '0': case 'Backspace': set(defaultValue); break;
          default: return;
        }
        e.preventDefault();
      }}
    >
      <span id={`${id}-name`}>{label}</span>
      <span className="tablet-value">{format(value)}</span>
      <span className="tablet-wedge" aria-hidden="true">
        {tablets[kind]}
        <span className="tablet-index" style={{ left: `${100 * (value - min) / (max - min)}%` }} />
      </span>
    </div>
  );
}

interface TrimPanelProps {
  trim: ColoristTrim;
  onChange: (next: ColoristTrim) => void;
  onReset: () => void;
}

const signed = (n: number) => n > 0 ? `+${n}` : String(n);
const trimTone = (v: number) => signed(Math.round(v * 100));

export function TrimPanel({ trim, onChange, onReset }: TrimPanelProps) {
  const update = (patch: Partial<ColoristTrim>) => onChange({ ...trim, ...patch });
  return (
    <div className="trim-panel">
      <div className="trim-header">
        <span>Three-way</span>
        <button type="button" className="leader" disabled={isIdentityTrim(trim)}
          aria-label="Reset colorist trim" onClick={onReset}>Reset</button>
      </div>
      <div className="wheels-row">
        <Trackball label="Shadows" value={trim.shadowTint ?? [0, 0]} onChange={(shadowTint) => update({ shadowTint })} />
        <Trackball label="Midtones" value={trim.midTint ?? [0, 0]} onChange={(midTint) => update({ midTint })} />
        <Trackball label="Highlights" value={trim.highTint ?? [0, 0]} onChange={(highTint) => update({ highTint })} />
      </div>
      <div className="trim-tablets">
        <StepTablet id="trim-exposure" label="Exposure" value={trim.exposure ?? 0}
          min={-1} max={1} step={.02} defaultValue={0}
          format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(2)} EV`} onChange={(exposure) => update({ exposure })} />
        <StepTablet id="trim-contrast" label="Contrast" value={trim.contrast ?? 0}
          min={-.5} max={.5} step={.01} defaultValue={0}
          format={(v) => `${signed(Math.round(v * 200))}%`} onChange={(contrast) => update({ contrast })} />
        <StepTablet id="trim-temp" kind="temp" label="Temp" value={trim.temp ?? 0}
          min={-1} max={1} step={.02} defaultValue={0}
          format={trimTone} onChange={(temp) => update({ temp })} />
        <StepTablet id="trim-tint" kind="tint" label="Tint" value={trim.tint ?? 0}
          min={-1} max={1} step={.02} defaultValue={0}
          format={trimTone} onChange={(tint) => update({ tint })} />
        <StepTablet id="trim-sat" kind="sat" label="Saturation" value={trim.saturation ?? 1}
          min={0} max={2} step={.02} defaultValue={1}
          format={(v) => `${Math.round(v * 100)}%`} onChange={(saturation) => update({ saturation })} />
        <StepTablet id="trim-hue" kind="hue" label="Hue" value={trim.hueShiftDeg ?? 0}
          min={-30} max={30} step={.5} defaultValue={0}
          format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}°`} onChange={(hueShiftDeg) => update({ hueShiftDeg })} />
      </div>
    </div>
  );
}
