import { useEffect, useRef, useState } from 'react';
import { applyLutCpu, type ImageDataLike, type Lut3D } from 'lut-match-core';
import { strengths } from '../useGrade';

export function Cinex({ source, luts, value, onChange }: {
  source: ImageDataLike; luts: Lut3D[]; value: number; onChange: (next: number) => void;
}) {
  const strip = useRef<HTMLDivElement>(null);
  const drag = useRef<number | null>(null);
  useEffect(() => {
    if (!luts.length || !strip.current) return;
    const { width, height, data } = source;
    const w = 88, h = 56;
    const scale = Math.min(width / w, height / h);
    const frame = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      const sy = Math.floor(height / 2 + (y + .5 - h / 2) * scale);
      for (let x = 0; x < w; x++) {
        const sx = Math.floor(width / 2 + (x + .5 - w / 2) * scale);
        const i = 4 * (sy * width + sx);
        const j = 4 * (y * w + x);
        frame[j] = data[i]!;
        frame[j + 1] = data[i + 1]!;
        frame[j + 2] = data[i + 2]!;
        frame[j + 3] = 255;
      }
    }
    strip.current.querySelectorAll('canvas').forEach((canvas, i) => {
      const result = applyLutCpu({ data: frame, width: w, height: h }, luts[i]!);
      canvas.getContext('2d')?.putImageData(new ImageData(new Uint8ClampedArray(result.data), w, h), 0, 0);
    });
  }, [source, luts]);

  function adjust(x: number, snap: boolean) {
    const { left, width } = strip.current!.getBoundingClientRect();
    const t = Math.min(6, Math.max(0, (x - left) * 7 / width - .5));
    onChange(snap ? strengths[Math.round(t)]! : Math.round(t * 100 / 6) / 100);
  }
  const percent = Math.round(value * 100);
  return <div id="strength" role="slider" tabIndex={0} aria-label="Strength" aria-busy={!luts.length}
    aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent} aria-valuetext={percent + '%'}
    onDoubleClick={() => onChange(1)}
    onKeyDown={e => {
      const step = e.shiftKey ? 10 : 1;
      const keys: Record<string, number> = { ArrowLeft: -step, ArrowDown: -step, ArrowRight: step,
        ArrowUp: step, Home: -100, End: 100, Backspace: 100, PageUp: 10, PageDown: -10 };
      if (keys[e.key] === undefined) return;
      e.preventDefault();
      onChange(Math.min(100, Math.max(0, percent + keys[e.key]!)) / 100);
    }}
    onPointerDown={e => {
      if (!e.isPrimary || e.button !== 0) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = e.clientX;
      if (e.pointerType !== 'touch') adjust(e.clientX, true);
    }}
    onPointerMove={e => {
      if (drag.current !== null && e.currentTarget.hasPointerCapture(e.pointerId)
        && Math.abs(e.clientX - drag.current) > 3) adjust(e.clientX, false);
    }}
    onPointerUp={e => {
      if (e.pointerType === 'touch' && e.isPrimary && drag.current !== null)
        adjust(e.clientX, Math.abs(e.clientX - drag.current) <= 3);
    }}
    onLostPointerCapture={() => { drag.current = null; }}>
    <div className="meter-label"><span>Strength</span><output>{percent}%</output></div>
    <div className="cinex film"><div ref={strip} className="steps">
      {strengths.map(s => <canvas key={s} width="88" height="56" data-strength={Math.round(s * 100)} />)}
      <i className="cue" style={{ left: (value * 6 + .5) / 7 * 100 + '%' }} />
    </div></div>
  </div>;
}

interface Still {
  id: string;
  label: string;
  previewUrl: string;
}

export function FilmStrip<T extends Still>({ name, frames, selected, onSelect, onAdd }: {
  name: 'sources' | 'looks'; frames: T[]; selected: string[]; onSelect: (frame: T) => void; onAdd: () => void;
}) {
  const looks = name === 'looks';
  const title = looks ? 'Look' : 'Source';
  const rail = useRef<HTMLDivElement>(null);
  const last = selected.at(-1);
  useEffect(() => {
    const row = rail.current;
    if (!row || !last || row.clientWidth >= row.scrollWidth) return;
    const active = Array.from(row.querySelectorAll('button'))
      .find(button => (button.dataset.look ?? button.dataset.source) === last);
    if (!active) return;
    const left = active.offsetLeft - 6;
    const right = active.offsetLeft + active.offsetWidth + 6 - row.clientWidth;
    if (left < row.scrollLeft) row.scrollLeft = left;
    else if (right > row.scrollLeft) row.scrollLeft = right;
  }, [last, selected.length]);

  return <section className="reel" id={name} aria-label={title}>
    <h2>{title} {looks && <span id="pool" className="mono">Pool {selected.length} / 5</span>}</h2>
    <div className="gate" ref={rail}><div className="film frames">
      {frames.map(frame => <button key={frame.id} type="button"
        data-source={looks ? undefined : frame.id} data-look={looks ? frame.id : undefined}
        aria-pressed={selected.includes(frame.id)} title={frame.label}
        onClick={() => onSelect(frame)}>
        <img src={frame.previewUrl} alt="" draggable={false} />
        <span>{frame.label}</span>
      </button>)}
      <button id={looks ? 'add-look' : 'load-source'} aria-label={looks ? 'Add look stills' : 'Load source'}
        className="add" disabled={looks && selected.length >= 5} onClick={onAdd}>
        <span aria-hidden="true">{looks ? '+' : '↑'}</span>
        <span>{looks ? 'Add' : 'Load'}</span>
      </button>
    </div></div>
  </section>;
}

export function IdtField<T extends string>({
  options,
  value,
  onChange,
  id = 'idt',
  label = 'IDT',
}: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (choice: T) => void;
  id?: string;
  label?: string;
}) {
  const [open, setOpen] = useState(false);
  const field = useRef<HTMLDivElement>(null);
  const index = Math.max(0, options.findIndex(opt => opt.value === value));
  useEffect(() => {
    if (!open) return;
    field.current?.querySelector<HTMLButtonElement>('[aria-selected=true]')?.focus();
    const outside = (e: PointerEvent) => {
      if (!field.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', outside);
    return () => document.removeEventListener('pointerdown', outside);
  }, [open]);

  function close() {
    setOpen(false);
    field.current?.querySelector('button')?.focus();
  }
  return <div className="idt" ref={field}
    onBlur={e => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}
    onKeyDown={e => {
      if (e.key === 'Escape') close();
      if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      if (!open) return setOpen(true);
      const items = Array.from(field.current!.querySelectorAll<HTMLButtonElement>('[role=option]'));
      const cur = items.indexOf(e.target as HTMLButtonElement);
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? items.length - 1 :
        (cur + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      items[next]?.focus();
    }}>
    <button id={id} className="idt-trigger" aria-expanded={open} aria-haspopup="listbox"
      aria-label={`${label} color space, ${options[index]!.label}`}
      onClick={() => setOpen(!open)}>{label} <span className="mono">{options[index]!.label}</span></button>
    {open && <div role="listbox" aria-label={`${label} color space`}>
      {options.map(o => <button role="option" tabIndex={-1} className="leader" key={o.value}
        data-idt={o.value} aria-selected={value === o.value} onClick={() => { onChange(o.value); close(); }}>{o.label}</button>)}
    </div>}
  </div>;
}
