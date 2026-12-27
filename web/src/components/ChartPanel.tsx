import { useState } from 'react';
import type { ChartMatchModel, ChartTargetName, IdtName } from 'lut-match-core';
import { IdtField } from './Film';

interface ChartPanelProps {
  srcIdt: IdtName;
  dstSpace: IdtName;
  idtOptions: { value: IdtName; label: string }[];
  target: ChartTargetName;
  useTetra: boolean;
  toneLock: boolean;
  highlightRolloff: boolean;
  canRolloff: boolean;
  showGrid: boolean;
  detectConfidence: number;
  detectMethod: 'auto' | 'fallback' | 'manual';
  model: ChartMatchModel | null;
  refChartLabel: string | null;
  refChartIdt: IdtName;
  refChartConfidence: number;
  refChartMethod: 'auto' | 'fallback' | 'manual' | 'none';
  refDemoLabel: string | null;
  activePatch: number | null;
  onActivePatchChange: (idx: number | null) => void;
  onSrcIdtChange: (v: IdtName) => void;
  onDstSpaceChange: (v: IdtName) => void;
  onTargetChange: (v: ChartTargetName) => void;
  onUseTetraChange: (v: boolean) => void;
  onToneLockChange: (v: boolean) => void;
  onRolloffChange: (v: boolean) => void;
  onShowGridChange: (v: boolean) => void;
  onAutoDetect: () => void;
  onFlip180: () => void;
  onLoadRefChart: () => void;
  onUseDemoRefChart: () => void;
  onRefChartIdtChange: (v: IdtName) => void;
  onFlipRefChart180: () => void;
}

function rgbCss(rgb: readonly [number, number, number]): string {
  const r = Math.round(Math.max(0, Math.min(1, rgb[0])) * 255);
  const g = Math.round(Math.max(0, Math.min(1, rgb[1])) * 255);
  const b = Math.round(Math.max(0, Math.min(1, rgb[2])) * 255);
  return `rgb(${r},${g},${b})`;
}

export function ChartPanel({
  srcIdt,
  dstSpace,
  idtOptions,
  target,
  useTetra,
  toneLock,
  highlightRolloff,
  canRolloff,
  showGrid,
  detectConfidence,
  detectMethod,
  model,
  refChartLabel,
  refChartIdt,
  refChartConfidence,
  refChartMethod,
  refDemoLabel,
  activePatch,
  onActivePatchChange,
  onSrcIdtChange,
  onDstSpaceChange,
  onTargetChange,
  onUseTetraChange,
  onToneLockChange,
  onRolloffChange,
  onShowGridChange,
  onAutoDetect,
  onFlip180,
  onLoadRefChart,
  onUseDemoRefChart,
  onRefChartIdtChange,
  onFlipRefChart180,
}: ChartPanelProps) {
  const [selectedPatch, setSelectedPatch] = useState<number | null>(null);
  const inspectIdx = activePatch ?? selectedPatch;
  const inspected = model && inspectIdx !== null ? model.patches[inspectIdx] : null;

  return (
    <section className="chart-panel" aria-label="24-patch ColorChecker calibration">
      <div className="row" role="group" aria-label="Chart alignment">
        <button type="button" id="chart-auto" className="leader" onClick={onAutoDetect}>
          Auto
        </button>
        <button type="button" id="chart-flip" className="leader" onClick={onFlip180}>
          Flip 180°
        </button>
        <button
          type="button"
          id="chart-grid-toggle"
          className="leader"
          aria-pressed={showGrid}
          onClick={() => onShowGridChange(!showGrid)}
        >
          Grid
        </button>
      </div>

      <div className="chart-spaces">
        <IdtField
          id="chart-src-idt"
          label="IN"
          options={idtOptions}
          value={srcIdt}
          onChange={onSrcIdtChange}
        />
        <IdtField
          id="chart-dst-space"
          label="OUT"
          options={idtOptions}
          value={dstSpace}
          onChange={onDstSpaceChange}
        />
      </div>

      <div className="chart-targets" role="group" aria-label="Reference chart standard">
        {(
          [
            ['classic-2014', "Classic '14"],
            ['classic-pre2014', "Pre-'14"],
            ['babelcolor-avg', 'BabelColor'],
            ['custom', 'B→A Cam'],
          ] as const
        ).map(([val, lbl]) => (
          <button
            key={val}
            type="button"
            className="leader chart-target-btn"
            data-chart-target={val}
            aria-pressed={target === val}
            title={val === 'custom' ? 'Match B-Cam chart directly to an A-Cam ColorChecker chart' : lbl}
            onClick={() => onTargetChange(val)}
          >
            {lbl}
          </button>
        ))}
      </div>

      {target === 'custom' && (
        <div className="chart-acam-bar" role="region" aria-label="A-Cam reference chart">
          <div className="row">
            <button type="button" id="chart-load-acam" className="leader" onClick={onLoadRefChart}>
              {refChartLabel ? 'Swap A-Cam' : 'Load A-Cam'}
            </button>
            {refDemoLabel && !refChartLabel && (
              <button type="button" id="chart-demo-acam" className="leader" onClick={onUseDemoRefChart}>
                Use {refDemoLabel}
              </button>
            )}
            {refChartLabel && (
              <button type="button" id="chart-flip-acam" className="leader" onClick={onFlipRefChart180}>
                Flip A 180°
              </button>
            )}
          </div>
          {refChartLabel ? (
            <div className="chart-acam-meta">
              <IdtField
                id="chart-ref-idt"
                label="A-CAM"
                options={idtOptions}
                value={refChartIdt}
                onChange={onRefChartIdtChange}
              />
              <span className="mono chart-acam-status">
                {refChartLabel} ·{' '}
                {refChartMethod === 'auto'
                  ? `LOCK ${Math.round(refChartConfidence * 100)}%`
                  : refChartMethod === 'manual'
                    ? 'FLIPPED'
                    : 'LOW LOCK'}
              </span>
            </div>
          ) : (
            <p className="mono chart-acam-hint">
              Load an A-Cam chart frame (holding Classic &apos;14 until A-Cam is set).
            </p>
          )}
        </div>
      )}

      <div className="row chart-stages" role="group" aria-label="Scene-linear solver stages">
        <button
          type="button"
          id="chart-tetra"
          className="leader chart-stage-btn"
          aria-pressed={useTetra}
          onClick={() => onUseTetraChange(!useTetra)}
        >
          Tetra 6V
        </button>
        <button
          type="button"
          id="chart-tone-lock"
          className="leader chart-stage-btn"
          aria-pressed={toneLock}
          onClick={() => onToneLockChange(!toneLock)}
        >
          Tone Lock
        </button>
        <button
          type="button"
          id="chart-rolloff"
          className="leader chart-stage-btn"
          disabled={!canRolloff}
          aria-pressed={canRolloff && highlightRolloff}
          title={canRolloff ? 'C1 highlight shoulder rolloff (> 0.92)' : 'Available for sRGB / Rec.709 display output'}
          onClick={() => onRolloffChange(!highlightRolloff)}
        >
          Rolloff
        </button>
      </div>

      {model && (
        <div className="chart-audit" aria-label="24-patch calibration audit">
          <div className="chart-wall" role="list" aria-label="24 ColorChecker patches">
            {model.patches.map((p) => (
              <button
                key={p.index}
                type="button"
                role="listitem"
                aria-pressed={selectedPatch === p.index}
                className={`chart-chip${p.clipped ? ' is-clipped' : ''}${inspectIdx === p.index ? ' is-selected' : ''}`}
                aria-label={`Patch ${p.index + 1} ${p.name}: ΔE00 ${p.de00Before.toFixed(1)} to ${p.de00After.toFixed(1)}${p.clipped ? ' (clipped)' : ''}`}
                title={`#${p.index + 1} ${p.name} · ΔE00 ${p.de00Before.toFixed(2)} → ${p.de00After.toFixed(2)}${p.clipped ? ' [CLIPPED]' : ''}`}
                style={{
                  background: `linear-gradient(135deg, ${rgbCss(p.targetDisplayRgb)} 50%, ${rgbCss(p.correctedDisplayRgb)} 50%)`,
                }}
                onMouseEnter={() => onActivePatchChange(p.index)}
                onMouseLeave={() => onActivePatchChange(null)}
                onFocus={() => onActivePatchChange(p.index)}
                onBlur={() => onActivePatchChange(null)}
                onClick={() => setSelectedPatch((cur) => (cur === p.index ? null : p.index))}
              >
                {p.clipped && <i className="chip-clip" aria-hidden="true" />}
              </button>
            ))}
          </div>

          <div className="chart-ledger mono">
            {inspected ? (
              <div className="chart-inspect-line">
                <span>#{inspected.index + 1} {inspected.name}</span>
                <span>
                  ΔE {inspected.de00Before.toFixed(2)} → {inspected.de00After.toFixed(2)}
                  {inspected.clipped ? ' · CLIP' : ''}
                </span>
              </div>
            ) : (
              <div className="chart-inspect-line">
                <span>ΔE00 {model.meanDe00Before.toFixed(2)} → {model.meanDe00After.toFixed(2)}</span>
                <span>MAX {model.maxDe00After.toFixed(2)} · SKIN {model.skinDe00After.toFixed(2)}</span>
              </div>
            )}
            <div className="chart-sub-line">
              <span>
                EV {model.exposureEv >= 0 ? '+' : ''}{model.exposureEv.toFixed(2)} · DET {model.tetraMinDet.toFixed(2)}
              </span>
              <span>
                {detectMethod === 'manual'
                  ? 'MANUAL'
                  : detectMethod === 'auto'
                    ? `LOCK ${Math.round(detectConfidence * 100)}%`
                    : 'DRAG PINS'}
                {model.clippedIndices.length > 0 ? ` · ${model.clippedIndices.length} CLIP` : ''}
              </span>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
