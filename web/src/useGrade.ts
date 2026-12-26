import { useEffect, useMemo, useRef, useState } from 'react';
import {
  applyColoristTrim, createIdentityLut, fitLut, isIdentityTrim,
  type ColoristTrim, type FitLutOptions, type Lut3D,
} from 'lut-match-core';

export const strengths = [0, .17, .33, .5, .67, .83, 1];
const identity = createIdentityLut();

interface Job {
  options: FitLutOptions;
  strength: number;
}

function startFitter(deliver: (job: Job, lut: Lut3D) => void) {
  let worker: Worker | undefined;
  let sent: FitLutOptions | undefined;
  let active: Job | undefined;
  let queued: Job | undefined;
  let stopped = false;

  function finish(lut: Lut3D) {
    const job = active;
    active = undefined;
    if (!stopped && job) deliver(job, lut);
    if (queued) run(queued);
  }

  function run(job: Job) {
    if (stopped) return;
    if (active) {
      queued = active.options === job.options && active.strength === job.strength ? undefined : job;
      return;
    }
    active = job;
    queued = undefined;
    if (worker) {
      worker.postMessage({ options: sent === job.options ? undefined : job.options, strength: job.strength });
      sent = job.options;
    } else {
      requestAnimationFrame(() => {
        if (!stopped) finish(fitLut({ ...job.options, strength: job.strength }));
      });
    }
  }

  try {
    worker = new Worker(new URL('./fit.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = event => finish(event.data);
    worker.onerror = event => {
      event.preventDefault();
      worker?.terminate();
      worker = undefined;
      const next = queued ?? active;
      active = undefined;
      if (next) run(next);
    };
  } catch {
    worker = undefined;
  }
  return { run, stop() { stopped = true; worker?.terminate(); } };
}

export function useGrade(options: FitLutOptions, strength: number, trim: ColoristTrim, showStrip: boolean) {
  const fitter = useRef<ReturnType<typeof startFitter> | null>(null);
  const [result, setResult] = useState<{ options: FitLutOptions; cache: Map<number, Lut3D> }>();
  const [previous, setPrevious] = useState(identity);
  const [revision, setRevision] = useState(0);
  const cache = result?.options === options ? result.cache : undefined;
  const base = cache?.get(strength);

  useEffect(() => {
    const f = startFitter((job, lut) => {
      setResult(last => {
        const next = new Map(last?.options === job.options ? last.cache : []);
        for (const step of next.keys()) {
          if (!strengths.includes(step) && !strengths.includes(job.strength)) next.delete(step);
        }
        next.set(job.strength, lut);
        return { options: job.options, cache: next };
      });
    });
    fitter.current = f;
    return () => f.stop();
  }, []);

  useEffect(() => {
    if (!base) {
      fitter.current?.run({ options, strength });
      return;
    }
    if (base !== previous) {
      setPrevious(base);
      setRevision(n => n + 1);
    }
    if (showStrip) {
      const next = strengths.find(s => !cache?.has(s));
      if (next !== undefined) fitter.current?.run({ options, strength: next });
    }
  }, [cache, options, previous, showStrip, strength, base]);

  const grade = useMemo(() => (lut: Lut3D) => isIdentityTrim(trim)
    ? lut : applyColoristTrim(lut, trim, options.idt === 'srgb' || options.idt === 'rec709'),
    [trim, options.idt]);
  const lut = useMemo(() => grade(previous), [grade, previous]);
  const allReady = cache && strengths.every(step => cache.has(step));
  const strip = useMemo(() => showStrip && allReady
    ? strengths.map(step => grade(cache.get(step)!)) : [], [cache, grade, showStrip, allReady]);
  return { lut, strip, revision, fitting: base !== previous, fitMs: previous.diagnostics?.solveMs };
}
