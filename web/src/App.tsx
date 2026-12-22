import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  fitLut,
  generateHaldClut,
  serializeCube,
  type IdtName,
  type ImageDataLike,
  type Lut3D,
  type LutSize,
  type TransferMode,
} from 'lut-match-core';
import { Viewport } from './components/Viewport';
import { Scopes, type ScopeMode } from './components/Scopes';
import {
  ChevronDownIcon,
  CloseIcon,
  CubeMarkIcon,
  DownloadIcon,
  EyeIcon,
  GridCubeIcon,
  MoonIcon,
  PlusIcon,
  ScopeIcon,
  SlidersIcon,
  SplitCompareIcon,
  SunIcon,
  UploadIcon,
} from './components/Icons';
import {
  loadReferencePresets,
  loadSourceSamples,
  type SampleAsset,
} from './samples';

interface RefEntry {
  id: string;
  label: string;
  image: ImageDataLike;
  previewUrl: string;
  isCustom?: boolean;
}

const IDT_OPTIONS: { value: IdtName; label: string }[] = [
  { value: 'srgb', label: 'sRGB / Resolve CST' },
  { value: 'rec709', label: 'Rec.709' },
  { value: 'apple-log', label: 'Apple Log' },
  { value: 'slog3', label: 'S-Log3' },
  { value: 'vlog', label: 'V-Log' },
  { value: 'clog3', label: 'C-Log3' },
];

const MAX_REFS = 5;

async function decodeImageFile(file: File, maxDim = 1280): Promise<SampleAsset> {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error(`Failed to decode ${file.name}`));
    });

    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const width = Math.max(1, Math.round(img.naturalWidth * scale));
    const height = Math.max(1, Math.round(img.naturalHeight * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    ctx.drawImage(img, 0, 0, width, height);
    const imgData = ctx.getImageData(0, 0, width, height);

    return {
      id: `upload-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      label: file.name.replace(/\.[^.]+$/, ''),
      image: { width, height, data: imgData.data },
      previewUrl: canvas.toDataURL('image/jpeg', 0.86),
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const EMPTY_IMAGE: ImageDataLike = {
  width: 2,
  height: 2,
  data: new Uint8ClampedArray([
    128, 128, 128, 255, 128, 128, 128, 255,
    128, 128, 128, 255, 128, 128, 128, 255,
  ]),
};

const LOADING_ASSET: SampleAsset = {
  id: 'loading',
  label: 'Loading',
  image: EMPTY_IMAGE,
  previewUrl: '',
};

export function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>(() =>
    window.matchMedia?.('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
  );
  const [sourceSamples, setSourceSamples] = useState<SampleAsset[]>([]);
  const [customSource, setCustomSource] = useState<SampleAsset | null>(null);
  const [refPresets, setRefPresets] = useState<SampleAsset[]>([]);
  const [sourceAsset, setSourceAsset] = useState<SampleAsset>(LOADING_ASSET);
  const [references, setReferences] = useState<RefEntry[]>([]);

  const [idt, setIdt] = useState<IdtName>('srgb');
  const [mode, setMode] = useState<TransferMode>('balanced');
  const [gridSize, setGridSize] = useState<LutSize>(33);
  const [strength, setStrength] = useState(1.0);
  const [skinProtect, setSkinProtect] = useState(0.5);
  const [highlightRolloff, setHighlightRolloff] = useState(0.10);
  const [shadowLift, setShadowLift] = useState(0.0);
  const [smoothness, setSmoothness] = useState(0.35);

  const [splitPos, setSplitPos] = useState(0.5);
  const [comparingOriginal, setComparingOriginal] = useState(false);
  const [holdingKey, setHoldingKey] = useState(false);
  const [showScopes, setShowScopes] = useState(false);
  const [scopeMode, setScopeMode] = useState<ScopeMode>('vectorscope');
  const [mobileSheet, setMobileSheet] = useState<'none' | 'controls' | 'source'>('none');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const sourceInputRef = useRef<HTMLInputElement | null>(null);
  const refInputRef = useRef<HTMLInputElement | null>(null);
  const sheetTriggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    let active = true;
    Promise.all([loadSourceSamples(), loadReferencePresets()])
      .then(([srcs, refs]) => {
        if (!active) return;
        setSourceSamples(srcs);
        setRefPresets(refs);
        if (srcs[0]) setSourceAsset((prev) => (prev.id === 'loading' ? srcs[0]! : prev));
        if (refs[0]) setReferences((prev) => (prev.length === 0 ? [refs[0]!] : prev));
      })
      .catch((err) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : 'Failed to load samples');
      });
    return () => {
      active = false;
    };
  }, []);

  const { lut, inversionCount } = useMemo(() => {
    const activeRefs =
      references.length > 0 ? references : refPresets[0] ? [refPresets[0]] : [LOADING_ASSET];
    const solved: Lut3D = fitLut({
      source: sourceAsset.image,
      references: activeRefs.map((r) => r.image),
      size: gridSize,
      strength,
      skinProtect,
      highlightRolloff,
      shadowLift,
      smoothness,
      mode,
      idt,
      title: `lut-match ${sourceAsset.label}`,
    });
    return {
      lut: solved,
      inversionCount: solved.diagnostics?.inversionCount ?? 0,
    };
  }, [
    sourceAsset,
    references,
    refPresets,
    gridSize,
    strength,
    skinProtect,
    highlightRolloff,
    shadowLift,
    smoothness,
    mode,
    idt,
  ]);

  const handleLoadSourceFile = useCallback(async (file: File) => {
    try {
      setErrorMsg(null);
      const asset = await decodeImageFile(file);
      setCustomSource(asset);
      setSourceAsset(asset);
      setMobileSheet('none');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load source image');
    }
  }, []);

  const handleAddReferenceFiles = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    try {
      setErrorMsg(null);
      const decoded: RefEntry[] = [];
      for (const file of Array.from(files).slice(0, MAX_REFS)) {
        const asset = await decodeImageFile(file, 640);
        decoded.push({ ...asset, isCustom: true });
      }
      setReferences((prev) => [...prev, ...decoded].slice(0, MAX_REFS));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load reference image');
    }
  }, []);

  const handleTogglePresetRef = useCallback((preset: SampleAsset) => {
    setReferences((prev) => {
      const exists = prev.some((r) => r.id === preset.id);
      if (exists) {
        if (prev.length === 1) return prev;
        return prev.filter((r) => r.id !== preset.id);
      }
      if (prev.length >= MAX_REFS) {
        return [...prev.slice(1), preset];
      }
      return [...prev, preset];
    });
  }, []);

  const handleDownloadCube = useCallback(() => {
    const text = serializeCube(lut);
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    triggerDownload(blob, `lut-match-${gridSize}-${idt}.cube`);
  }, [lut, gridSize, idt]);

  const handleDownloadHald = useCallback(() => {
    const hald = generateHaldClut(lut);
    const canvas = document.createElement('canvas');
    canvas.width = hald.width;
    canvas.height = hald.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.putImageData(
      new ImageData(new Uint8ClampedArray(hald.data), hald.width, hald.height),
      0,
      0
    );
    canvas.toBlob((blob) => {
      if (blob) triggerDownload(blob, `lut-match-hald8-${idt}.png`);
    }, 'image/png');
  }, [lut, idt]);

  const closeSheet = useCallback(() => {
    setMobileSheet('none');
    sheetTriggerRef.current?.focus();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === '\\' && !e.repeat) {
        setHoldingKey(true);
      } else if (e.key === 'Escape' && mobileSheet !== 'none') {
        closeSheet();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === '\\') {
        setHoldingKey(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [closeSheet, mobileSheet]);

  const showOriginal = comparingOriginal || holdingKey;
  const splitActive = splitPos > 0.01 && splitPos < 0.99;
  const customRefs = references.filter((r) => r.isCustom);
  const allSources = customSource ? [customSource, ...sourceSamples] : sourceSamples;

  const toggleSplitView = () => {
    setComparingOriginal(false);
    setSplitPos((prev) => (prev > 0.01 && prev < 0.99 ? 0 : 0.5));
  };

  const renderSourceThumbs = () => (
    <div className="thumb-strip" role="group" aria-label="Source frame">
      {allSources.map((sample) => {
        const active = sourceAsset.id === sample.id;
        return (
          <button
            key={sample.id}
            type="button"
            className={`thumb-btn ${active ? 'is-active' : ''}`}
            aria-label={`Source: ${sample.label}`}
            aria-pressed={active}
            title={sample.label}
            onClick={() => {
              setSourceAsset(sample);
              if (mobileSheet === 'source') setMobileSheet('none');
            }}
          >
            <img src={sample.previewUrl} alt="" />
          </button>
        );
      })}
      <button
        type="button"
        className="thumb-btn thumb-add"
        aria-label="Upload source image"
        title="Upload source image"
        onClick={() => sourceInputRef.current?.click()}
      >
        <UploadIcon size={15} />
      </button>
    </div>
  );

  const renderLookThumbs = () => (
    <div className="thumb-strip thumb-strip-looks" role="group" aria-label="Reference looks">
      {refPresets.map((preset) => {
        const active = references.some((r) => r.id === preset.id);
        return (
          <button
            key={preset.id}
            type="button"
            className={`thumb-btn ${active ? 'is-active' : ''}`}
            aria-label={`Look: ${preset.label}`}
            aria-pressed={active}
            title={preset.label}
            onClick={() => handleTogglePresetRef(preset)}
          >
            <img src={preset.previewUrl} alt="" />
          </button>
        );
      })}
      {customRefs.map((ref) => (
        <div key={ref.id} className="thumb-btn is-active thumb-custom" title={ref.label}>
          <img src={ref.previewUrl} alt="" />
          {references.length > 1 && (
            <button
              type="button"
              className="thumb-remove"
              aria-label={`Remove ${ref.label}`}
              onClick={() => setReferences((prev) => prev.filter((item) => item.id !== ref.id))}
            >
              <CloseIcon size={10} />
            </button>
          )}
        </div>
      ))}
      <button
        type="button"
        className="thumb-btn thumb-add"
        disabled={references.length >= MAX_REFS}
        aria-label="Add reference still"
        title="Add reference still"
        onClick={() => refInputRef.current?.click()}
      >
        <PlusIcon size={15} />
      </button>
    </div>
  );

  const renderControlSections = (inMobileSheet = false) => (
    <>
      {errorMsg && (
        <div className="error-banner" role="alert">
          <span>{errorMsg}</span>
          <button
            type="button"
            className="icon-btn icon-btn-sm"
            aria-label="Dismiss error"
            onClick={() => setErrorMsg(null)}
          >
            <CloseIcon size={13} />
          </button>
        </div>
      )}

      {!inMobileSheet && (
        <>
          <div className="rail-group">
            <div className="group-head">
              <span className="group-label">Source</span>
            </div>
            {renderSourceThumbs()}
          </div>

          <div className="rail-group">
            <div className="group-head">
              <span className="group-label">Look</span>
              {references.length > 1 && <span className="count-tag">{references.length}/5</span>}
            </div>
            {renderLookThumbs()}
          </div>

          <div className="rail-group">
            <div className="segmented segmented-fill" role="group" aria-label="Transfer mode">
              {(['balanced', 'creative'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={mode === m}
                  className={`segmented-btn ${mode === m ? 'is-active' : ''}`}
                  onClick={() => setMode(m)}
                >
                  {m === 'balanced' ? 'Balanced' : 'Creative'}
                </button>
              ))}
            </div>
          </div>
        </>
      )}

      <div className="rail-group">
        <SliderControl
          id="slider-strength"
          label="Strength"
          value={strength}
          min={0}
          max={1}
          step={0.01}
          defaultValue={1.0}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={setStrength}
        />
        <SliderControl
          id="slider-skin"
          label="Skin"
          value={skinProtect}
          min={0}
          max={1}
          step={0.01}
          defaultValue={0.5}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={setSkinProtect}
        />
      </div>

      <details
        className="rail-details"
        onToggle={(e) => {
          if (e.currentTarget.open) {
            e.currentTarget.scrollIntoView({ behavior: 'instant', block: 'nearest' });
          }
        }}
      >
        <summary className="details-summary">
          <span className="details-title">
            <SlidersIcon size={14} />
            Refine
          </span>
          <ChevronDownIcon className="details-chevron" size={14} />
        </summary>
        <div className="details-body">
          <SliderControl
            id="slider-rolloff"
            label="Highlights"
            value={highlightRolloff}
            min={0}
            max={1}
            step={0.01}
            defaultValue={0.10}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={setHighlightRolloff}
          />
          <SliderControl
            id="slider-shadow"
            label="Shadows"
            value={shadowLift}
            min={-0.25}
            max={0.25}
            step={0.01}
            defaultValue={0.0}
            bipolar
            format={(v) => {
              const pct = Math.round(v * 100);
              return pct === 0 ? '0%' : `${pct > 0 ? '+' : ''}${pct}%`;
            }}
            onChange={setShadowLift}
          />
          <SliderControl
            id="slider-smooth"
            label="Smooth"
            value={smoothness}
            min={0}
            max={1}
            step={0.01}
            defaultValue={0.35}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={setSmoothness}
          />
        </div>
      </details>

      <details
        className="rail-details"
        onToggle={(e) => {
          if (e.currentTarget.open) {
            e.currentTarget.scrollIntoView({ behavior: 'instant', block: 'nearest' });
          }
        }}
      >
        <summary className="details-summary">
          <span className="details-title">
            <GridCubeIcon size={14} />
            LUT
          </span>
          <ChevronDownIcon className="details-chevron" size={14} />
        </summary>
        <div className="details-body">
          <select
            id="idt-select"
            className="select-input"
            aria-label="Input color space"
            value={idt}
            onChange={(e) => setIdt(e.target.value as IdtName)}
          >
            {IDT_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <div className="segmented segmented-fill" role="group" aria-label="LUT grid size">
            {([17, 33, 65] as const).map((sz) => (
              <button
                key={sz}
                type="button"
                aria-pressed={gridSize === sz}
                className={`segmented-btn ${gridSize === sz ? 'is-active' : ''}`}
                onClick={() => setGridSize(sz)}
              >
                {sz}³
              </button>
            ))}
          </div>

          <button type="button" className="btn btn-full" onClick={handleDownloadHald}>
            <DownloadIcon size={14} />
            HaldCLUT .png
          </button>

          <div className="lut-meta" aria-live="polite">
            {inversionCount} {inversionCount === 1 ? 'inversion' : 'inversions'}
          </div>
        </div>
      </details>
    </>
  );

  return (
    <div className="studio-shell">
      <input
        ref={sourceInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="sr-only-input"
        aria-label="Upload source image"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleLoadSourceFile(file);
          e.target.value = '';
        }}
      />
      <input
        ref={refInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        className="sr-only-input"
        aria-label="Upload reference stills"
        onChange={(e) => {
          void handleAddReferenceFiles(e.target.files);
          e.target.value = '';
        }}
      />

      <header className="topbar">
        <div className="topbar-left">
          <CubeMarkIcon size={18} className="brand-mark" />
          <span className="brand">lut-match</span>
        </div>

        <div className="topbar-actions">
          <button
            type="button"
            className={`icon-btn desktop-only ${showOriginal ? 'is-active' : ''}`}
            aria-label="Toggle original image"
            aria-pressed={showOriginal}
            title="Show original (\ to hold)"
            onClick={() => setComparingOriginal((v) => !v)}
          >
            <EyeIcon size={16} />
          </button>

          <button
            type="button"
            className={`icon-btn ${splitActive && !showOriginal ? 'is-active' : ''}`}
            aria-label="Toggle split comparison"
            aria-pressed={splitActive && !showOriginal}
            title="Toggle split wipe"
            onClick={toggleSplitView}
          >
            <SplitCompareIcon size={16} />
          </button>

          <button
            type="button"
            className={`icon-btn ${showScopes ? 'is-active' : ''}`}
            aria-label="Toggle color scopes"
            aria-pressed={showScopes}
            title="Color scopes"
            onClick={() => setShowScopes((v) => !v)}
          >
            <ScopeIcon size={16} />
          </button>

          <button
            type="button"
            className="icon-btn"
            aria-label="Toggle color theme"
            title={theme === 'dark' ? 'Light theme' : 'Dark theme'}
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          >
            {theme === 'dark' ? <SunIcon size={16} /> : <MoonIcon size={16} />}
          </button>

          <button
            type="button"
            className="btn btn-primary"
            aria-label="Download .cube LUT"
            onClick={handleDownloadCube}
          >
            <DownloadIcon size={14} />
            .cube
          </button>
        </div>
      </header>

      <main className="workspace">
        <section className="stage-column" aria-label="Grading viewport">
          <Viewport
            source={sourceAsset.image}
            lut={lut}
            splitPos={splitPos}
            onSplitChange={setSplitPos}
            comparingOriginal={showOriginal}
            onDropImageFile={handleLoadSourceFile}
          />

          {showScopes && (
            <div className="mobile-scopes-slot">
              <Scopes
                source={sourceAsset.image}
                lut={lut}
                comparingOriginal={showOriginal}
                mode={scopeMode}
                onModeChange={setScopeMode}
                onClose={() => setShowScopes(false)}
              />
            </div>
          )}
        </section>

        <aside className="control-rail" aria-label="Grading controls">
          <div className="rail-scroll">{renderControlSections()}</div>
          {showScopes && (
            <div className="desktop-scopes-slot">
              <Scopes
                source={sourceAsset.image}
                lut={lut}
                comparingOriginal={showOriginal}
                mode={scopeMode}
                onModeChange={setScopeMode}
                onClose={() => setShowScopes(false)}
              />
            </div>
          )}
        </aside>
      </main>

      <div className="mobile-dock" aria-label="Quick controls">
        <div className="mobile-looks-bar">
          {renderLookThumbs()}
          {references.length > 1 && <span className="mobile-look-badge">{references.length}/5</span>}
        </div>
        <div className="mobile-action-bar">
          <button
            type="button"
            className={`source-dock-btn ${mobileSheet === 'source' ? 'is-active' : ''}`}
            aria-label="Choose source image"
            aria-expanded={mobileSheet === 'source'}
            onClick={(e) => {
              sheetTriggerRef.current = e.currentTarget;
              setMobileSheet((s) => (s === 'source' ? 'none' : 'source'));
            }}
          >
            {sourceAsset.previewUrl ? (
              <>
                <img src={sourceAsset.previewUrl} alt="" />
                <span className="source-dock-badge" aria-hidden="true">
                  <UploadIcon size={10} />
                </span>
              </>
            ) : (
              <UploadIcon size={16} />
            )}
          </button>

          <div className="segmented segmented-fill" role="group" aria-label="Transfer mode">
            {(['balanced', 'creative'] as const).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                className={`segmented-btn ${mode === m ? 'is-active' : ''}`}
                onClick={() => setMode(m)}
              >
                {m === 'balanced' ? 'Balanced' : 'Creative'}
              </button>
            ))}
          </div>

          <button
            type="button"
            className={`icon-btn ${mobileSheet === 'controls' ? 'is-active' : ''}`}
            aria-label="Adjust LUT settings"
            aria-expanded={mobileSheet === 'controls'}
            onClick={(e) => {
              sheetTriggerRef.current = e.currentTarget;
              setMobileSheet((s) => (s === 'controls' ? 'none' : 'controls'));
            }}
          >
            <SlidersIcon size={18} />
          </button>
        </div>
      </div>

      {mobileSheet !== 'none' && (
        <div
          className={`sheet-backdrop ${mobileSheet === 'controls' ? 'sheet-transparent' : ''}`}
          onClick={closeSheet}
        >
          <div
            className="mobile-sheet"
            role="dialog"
            aria-label={mobileSheet === 'source' ? 'Source image' : 'Grading controls'}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="sheet-head">
              <span className="group-label">{mobileSheet === 'source' ? 'Source' : 'Adjust'}</span>
              <button
                type="button"
                className="icon-btn icon-btn-sm"
                aria-label="Close panel"
                onClick={closeSheet}
              >
                <CloseIcon size={16} />
              </button>
            </div>
            <div className="sheet-body">
              {mobileSheet === 'source' ? renderSourceThumbs() : renderControlSections(true)}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

interface SliderControlProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  bipolar?: boolean;
  format: (v: number) => string;
  onChange: (v: number) => void;
}

function SliderControl({
  id,
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  bipolar = false,
  format,
  onChange,
}: SliderControlProps) {
  const pct = ((value - min) / (max - min)) * 100;
  const fillLeft = bipolar ? Math.min(50, pct) : 0;
  const fillWidth = bipolar ? Math.abs(pct - 50) : pct;

  return (
    <div className="slider-row">
      <div className="slider-head">
        <label className="slider-label" htmlFor={id}>
          {label}
        </label>
        <span className="slider-value">{format(value)}</span>
      </div>
      <div className="range-wrap">
        <div className="range-track" aria-hidden="true">
          {bipolar && <span className="range-center-tick" />}
          <span
            className="range-fill"
            style={{ left: `${fillLeft}%`, width: `${fillWidth}%` }}
          />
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
