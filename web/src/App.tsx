import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  applyColoristTrim,
  applyLutCpu,
  fitLut,
  generateHaldClut,
  isIdentityTrim,
  serializeCube,
  serializeXmpProfile,
  type ColoristTrim,
  type IdtName,
  type ImageDataLike,
  type Lut3D,
  type LutSize,
  type TransferMode,
} from 'lut-match-core';
import { Viewport } from './components/Viewport';
import { Scopes, type ScopeMode } from './components/Scopes';
import { TrimPanel } from './components/TrimPanel';
import {
  CheckIcon,
  CloseIcon,
  CopyIcon,
  CubeMarkIcon,
  DownloadIcon,
  EyeIcon,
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
  badge?: string;
  image: ImageDataLike;
  previewUrl: string;
  isCustom?: boolean;
}

type RailTab = 'match' | 'trim' | 'export';

const IDT_OPTIONS: { value: IdtName; label: string }[] = [
  { value: 'srgb', label: 'sRGB / Display' },
  { value: 'rec709', label: 'Rec.709' },
  { value: 'apple-log', label: 'Apple Log' },
  { value: 'slog3', label: 'Sony S-Log3' },
  { value: 'vlog', label: 'Panasonic V-Log' },
  { value: 'clog3', label: 'Canon C-Log3' },
];

const MAX_REFS = 5;
const EMPTY_TRIM: ColoristTrim = {};

function isVideoFile(file: File): boolean {
  return file.type.startsWith('video/') || /\.(mp4|m4v|webm|mov|mkv)$/i.test(file.name);
}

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
      kind: 'image',
      image: { width, height, data: new Uint8ClampedArray(imgData.data) },
      previewUrl: canvas.toDataURL('image/jpeg', 0.86),
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function decodeVideoFile(file: File, maxDim = 960): Promise<SampleAsset> {
  const objectUrl = URL.createObjectURL(file);
  try {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.src = objectUrl;

    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        cleanup();
        reject(new Error(`Timed out decoding video ${file.name}`));
      }, 12000);
      const cleanup = () => {
        window.clearTimeout(timer);
        video.onloadeddata = null;
        video.onerror = null;
      };
      video.onloadeddata = () => {
        cleanup();
        resolve();
      };
      video.onerror = () => {
        cleanup();
        reject(new Error(`Failed to decode video ${file.name}`));
      };
    });

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 360;
    const scale = Math.min(1, maxDim / Math.max(vw, vh));
    const width = Math.max(1, Math.round(vw * scale));
    const height = Math.max(1, Math.round(vh * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    ctx.drawImage(video, 0, 0, width, height);
    const imgData = ctx.getImageData(0, 0, width, height);

    return {
      id: `upload-vid-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      label: file.name.replace(/\.[^.]+$/, ''),
      badge: 'VID',
      kind: 'video',
      videoSources: [{ src: objectUrl, type: file.type || 'video/mp4' }],
      objectUrl,
      image: { width, height, data: new Uint8ClampedArray(imgData.data) },
      previewUrl: canvas.toDataURL('image/jpeg', 0.84),
    };
  } catch (err) {
    URL.revokeObjectURL(objectUrl);
    throw err;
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
  const [liveScopeSource, setLiveScopeSource] = useState<ImageDataLike | null>(null);

  const [railTab, setRailTab] = useState<RailTab>('match');
  const [idt, setIdt] = useState<IdtName>('srgb');
  const [mode, setMode] = useState<TransferMode>('balanced');
  const [gridSize, setGridSize] = useState<LutSize>(33);
  const [strength, setStrength] = useState(1.0);
  const [skinProtect, setSkinProtect] = useState(0.5);
  const [highlightRolloff, setHighlightRolloff] = useState(0.08);
  const [shadowLift, setShadowLift] = useState(0.0);
  const [smoothness, setSmoothness] = useState(0.35);
  const [trim, setTrim] = useState<ColoristTrim>(EMPTY_TRIM);

  const [splitPos, setSplitPos] = useState(0.5);
  const [comparingOriginal, setComparingOriginal] = useState(false);
  const [holdingKey, setHoldingKey] = useState(false);
  const [showScopes, setShowScopes] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 900 : true
  );
  const [scopeMode, setScopeMode] = useState<ScopeMode>('cube3d');
  const [mobileSheet, setMobileSheet] = useState<'none' | 'controls' | 'source'>('none');
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const sourceInputRef = useRef<HTMLInputElement | null>(null);
  const refInputRef = useRef<HTMLInputElement | null>(null);
  const sheetTriggerRef = useRef<HTMLButtonElement | null>(null);
  const getCurrentFrameRef = useRef<(() => ImageDataLike) | null>(null);
  const mountedRef = useRef(true);
  const uploadGenRef = useRef(0);
  const customObjectUrlRef = useRef<string | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (customObjectUrlRef.current) {
        URL.revokeObjectURL(customObjectUrlRef.current);
        customObjectUrlRef.current = null;
      }
    };
  }, []);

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

  // Reset live video scope buffer when switching source
  useEffect(() => {
    setLiveScopeSource(null);
  }, [sourceAsset.id]);

  // Step 1: Fit base 3D LUT (~28 ms, cached while dragging Trim wheels!)
  const baseLut = useMemo<Lut3D>(() => {
    const activeRefs =
      references.length > 0 ? references : refPresets[0] ? [refPresets[0]] : [LOADING_ASSET];
    return fitLut({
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

  // Step 2: Bake live 3-way Colorist Trim in <2 ms at 60 fps
  const { lut, inversionCount } = useMemo(() => {
    const trimmed = isIdentityTrim(trim)
      ? baseLut
      : applyColoristTrim(baseLut, trim, idt === 'srgb' || idt === 'rec709');
    return {
      lut: trimmed,
      inversionCount: trimmed.diagnostics?.inversionCount ?? 0,
    };
  }, [baseLut, trim, idt]);

  const handleSelectSource = useCallback(
    (sample: SampleAsset) => {
      uploadGenRef.current += 1;
      setSourceAsset(sample);
      if (sample.defaultIdt) {
        setIdt(sample.defaultIdt);
      }
      if (sample.recommendedRefId) {
        const match = refPresets.find((r) => r.id === sample.recommendedRefId);
        if (match) setReferences([match]);
      }
      if (mobileSheet === 'source') setMobileSheet('none');
    },
    [refPresets, mobileSheet]
  );

  const handleLoadSourceFile = useCallback(async (file: File) => {
    const gen = ++uploadGenRef.current;
    try {
      setErrorMsg(null);
      const asset = isVideoFile(file)
        ? await decodeVideoFile(file)
        : await decodeImageFile(file);
      if (!mountedRef.current || gen !== uploadGenRef.current) {
        if (asset.objectUrl) URL.revokeObjectURL(asset.objectUrl);
        return;
      }
      if (customObjectUrlRef.current && customObjectUrlRef.current !== asset.objectUrl) {
        URL.revokeObjectURL(customObjectUrlRef.current);
      }
      customObjectUrlRef.current = asset.objectUrl ?? null;
      setCustomSource(asset);
      setSourceAsset(asset);
      setMobileSheet('none');
    } catch (err) {
      if (!mountedRef.current || gen !== uploadGenRef.current) return;
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load source media');
    }
  }, []);

  const handleFitVideoFrame = useCallback((frame: ImageDataLike) => {
    setSourceAsset((prev) => ({
      ...prev,
      image: frame,
    }));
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

  const slug = useMemo(
    () =>
      `lut-match-${gridSize}-${idt}`.replace(/[^a-z0-9_-]+/gi, '-').toLowerCase(),
    [gridSize, idt]
  );

  const handleDownloadCube = useCallback(() => {
    const text = serializeCube(lut);
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    triggerDownload(blob, `${slug}.cube`);
  }, [lut, slug]);

  const handleDownloadXmp = useCallback(() => {
    const activeLook = references[0]?.label ?? 'Film Look';
    const xml = serializeXmpProfile(lut, {
      title: `${activeLook} (${idt})`,
      group: 'lut-match',
      description: `Fitted by lut-match (${mode}, ${idt})`,
    });
    const blob = new Blob([xml], { type: 'application/rdf+xml;charset=utf-8' });
    triggerDownload(blob, `${slug}.xmp`);
  }, [lut, references, idt, mode, slug]);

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

  const handleDownloadFrame = useCallback(() => {
    const activeFrame = getCurrentFrameRef.current?.() ?? sourceAsset.image;
    const graded = applyLutCpu(activeFrame, lut);
    const canvas = document.createElement('canvas');
    canvas.width = graded.width;
    canvas.height = graded.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const bytes =
      graded.data instanceof Uint8ClampedArray
        ? new Uint8ClampedArray(graded.data)
        : new Uint8ClampedArray(
            Array.from(graded.data, (v) => Math.round(Math.max(0, Math.min(1, v)) * 255))
          );
    ctx.putImageData(new ImageData(bytes, graded.width, graded.height), 0, 0);
    canvas.toBlob((blob) => {
      if (blob) triggerDownload(blob, `graded-${sourceAsset.id}.png`);
    }, 'image/png');
  }, [lut, sourceAsset]);

  const ffmpegSnippet = `ffmpeg -i input.mp4 -vf "lut3d=file=${slug}.cube:interp=tetrahedral" -c:a copy graded.mp4`;

  const handleCopyFfmpeg = useCallback(() => {
    if (!navigator.clipboard?.writeText) {
      setErrorMsg('Clipboard copy is unavailable in this browser context');
      return;
    }
    void navigator.clipboard
      .writeText(ffmpegSnippet)
      .then(() => {
        setCopiedCmd(true);
        setTimeout(() => setCopiedCmd(false), 1800);
      })
      .catch(() => {
        setErrorMsg('Clipboard copy was blocked by browser permissions');
      });
  }, [ffmpegSnippet]);

  const closeSheet = useCallback(() => {
    setMobileSheet('none');
    sheetTriggerRef.current?.focus();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === '\\' && !e.repeat) {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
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
    const onBlur = () => setHoldingKey(false);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [closeSheet, mobileSheet]);

  const showOriginal = comparingOriginal || holdingKey;
  const splitActive = splitPos > 0.01 && splitPos < 0.99;
  const customRefs = references.filter((r) => r.isCustom);
  const allSources = customSource ? [customSource, ...sourceSamples] : sourceSamples;
  const trimDirty = !isIdentityTrim(trim);
  const scopeInput = liveScopeSource ?? sourceAsset.image;

  const toggleSplitView = () => {
    setComparingOriginal(false);
    setSplitPos((prev) => (prev > 0.01 && prev < 0.99 ? 0 : 0.5));
  };

  const renderSourceThumbs = () => (
    <div className="thumb-strip" role="group" aria-label="Source media">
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
            onClick={() => handleSelectSource(sample)}
          >
            <img src={sample.previewUrl} alt="" />
            {sample.badge && <span className="thumb-badge">{sample.badge}</span>}
          </button>
        );
      })}
      <button
        type="button"
        className="thumb-btn thumb-add"
        aria-label="Upload source image or video"
        title="Upload photo or MP4/WebM video"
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
            {preset.badge && <span className="thumb-badge">{preset.badge}</span>}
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
              <span className="count-tag">{sourceAsset.label}</span>
            </div>
            {renderSourceThumbs()}
          </div>

          <div className="rail-group">
            <div className="group-head">
              <span className="group-label">Look</span>
              <span className="count-tag">
                {references.length > 1 ? `${references.length}/5` : references[0]?.label ?? ''}
              </span>
            </div>
            {renderLookThumbs()}
          </div>
        </>
      )}

      <div
        className="segmented segmented-fill"
        role="tablist"
        aria-label="Grading section"
        onKeyDown={(e) => {
          if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
          e.preventDefault();
          const tabs: readonly RailTab[] = ['match', 'trim', 'export'];
          const cur = tabs.indexOf(railTab);
          const next = (cur + (e.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
          setRailTab(tabs[next]!);
          const btns = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
          btns[next]?.focus();
        }}
      >
        {(
          [
            ['match', 'Match'],
            ['trim', trimDirty ? 'Trim •' : 'Trim'],
            ['export', 'Export'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            id={`${inMobileSheet ? 'm' : 'd'}-tab-${id}`}
            type="button"
            role="tab"
            aria-selected={railTab === id}
            aria-controls={`${inMobileSheet ? 'm' : 'd'}-panel-${id}`}
            tabIndex={railTab === id ? 0 : -1}
            className={`segmented-btn ${railTab === id ? 'is-active' : ''}`}
            onClick={() => setRailTab(id)}
          >
            {label}
          </button>
        ))}
      </div>

      {railTab === 'match' && (
        <div
          id={`${inMobileSheet ? 'm' : 'd'}-panel-match`}
          role="tabpanel"
          aria-labelledby={`${inMobileSheet ? 'm' : 'd'}-tab-match`}
          className="rail-group"
        >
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

          <select
            id="idt-select"
            className="select-input"
            aria-label="Input color space"
            value={idt}
            onChange={(e) => setIdt(e.target.value as IdtName)}
          >
            {IDT_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                IDT: {opt.label}
              </option>
            ))}
          </select>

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
            label="Skin Protect"
            value={skinProtect}
            min={0}
            max={1}
            step={0.01}
            defaultValue={0.5}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={setSkinProtect}
          />
          <SliderControl
            id="slider-rolloff"
            label="Highlights"
            value={highlightRolloff}
            min={0}
            max={1}
            step={0.01}
            defaultValue={0.08}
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
            label="Smoothness"
            value={smoothness}
            min={0}
            max={1}
            step={0.01}
            defaultValue={0.35}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={setSmoothness}
          />
        </div>
      )}

      {railTab === 'trim' && (
        <div
          id={`${inMobileSheet ? 'm' : 'd'}-panel-trim`}
          role="tabpanel"
          aria-labelledby={`${inMobileSheet ? 'm' : 'd'}-tab-trim`}
        >
          <TrimPanel trim={trim} onChange={setTrim} onReset={() => setTrim(EMPTY_TRIM)} />
        </div>
      )}

      {railTab === 'export' && (
        <div
          id={`${inMobileSheet ? 'm' : 'd'}-panel-export`}
          role="tabpanel"
          aria-labelledby={`${inMobileSheet ? 'm' : 'd'}-tab-export`}
          className="rail-group"
        >
          <div className="group-head">
            <span className="group-label">Lattice Grid</span>
            <span className="count-tag">{inversionCount} inv</span>
          </div>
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

          <div className="export-grid">
            <button type="button" className="btn btn-primary btn-full" onClick={handleDownloadCube}>
              <DownloadIcon size={14} />
              .cube ({gridSize}³)
            </button>
            <button type="button" className="btn btn-full" onClick={handleDownloadXmp}>
              <DownloadIcon size={14} />
              Lightroom .xmp
            </button>
            <button type="button" className="btn btn-full" onClick={handleDownloadHald}>
              <DownloadIcon size={14} />
              HaldCLUT .png
            </button>
            <button type="button" className="btn btn-full" onClick={handleDownloadFrame}>
              <DownloadIcon size={14} />
              Graded Frame .png
            </button>
          </div>

          <div className="snippet-box">
            <div className="group-head">
              <span className="group-label">FFmpeg Pipeline</span>
              <button
                type="button"
                className="text-btn"
                aria-label="Copy FFmpeg command"
                onClick={handleCopyFfmpeg}
              >
                {copiedCmd ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
                {copiedCmd ? 'Copied' : 'Copy'}
              </button>
            </div>
            <code className="snippet-code">{ffmpegSnippet}</code>
          </div>
        </div>
      )}
    </>
  );

  return (
    <div className={`studio-shell ${mobileSheet === 'controls' ? 'has-controls-sheet' : ''}`}>
      <input
        ref={sourceInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,video/mp4,video/webm,video/quicktime"
        className="sr-only-input"
        aria-label="Upload source image or video"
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
            title="Scopes & 3D RGB Lattice"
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
            className="btn desktop-only"
            aria-label="Download Lightroom .xmp profile"
            title="Download Adobe Lightroom / Camera Raw .xmp Creative Profile"
            onClick={handleDownloadXmp}
          >
            <DownloadIcon size={14} />
            .xmp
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
            videoSources={sourceAsset.videoSources}
            lut={lut}
            splitPos={splitPos}
            onSplitChange={setSplitPos}
            comparingOriginal={showOriginal}
            onDropFile={handleLoadSourceFile}
            onFitVideoFrame={sourceAsset.kind === 'video' ? handleFitVideoFrame : undefined}
            onScopeFrame={showScopes && scopeMode !== 'cube3d' ? setLiveScopeSource : undefined}
            getCurrentFrameRef={getCurrentFrameRef}
            attribution={sourceAsset.attribution}
          />

          {showScopes && (
            <div className="mobile-scopes-slot">
              <Scopes
                source={scopeInput}
                lut={lut}
                comparingOriginal={showOriginal}
                mode={scopeMode}
                onModeChange={setScopeMode}
                onClose={() => setShowScopes(false)}
                inversionCount={inversionCount}
              />
            </div>
          )}
        </section>

        <aside className="control-rail" aria-label="Grading controls">
          <div className="rail-scroll">{renderControlSections()}</div>
          {showScopes && (
            <div className="desktop-scopes-slot">
              <Scopes
                source={scopeInput}
                lut={lut}
                comparingOriginal={showOriginal}
                mode={scopeMode}
                onModeChange={setScopeMode}
                onClose={() => setShowScopes(false)}
                inversionCount={inversionCount}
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
            aria-label="Choose source image or video"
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
            className={`icon-btn ${showOriginal ? 'is-active' : ''}`}
            aria-label="Toggle original image"
            aria-pressed={showOriginal}
            onClick={() => setComparingOriginal((v) => !v)}
          >
            <EyeIcon size={17} />
          </button>

          <button
            type="button"
            className={`icon-btn ${mobileSheet === 'controls' ? 'is-active' : ''}`}
            aria-label="Adjust LUT and trim controls"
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
            aria-label={mobileSheet === 'source' ? 'Source media' : 'Grading controls'}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="sheet-head">
              <span className="group-label">{mobileSheet === 'source' ? 'Source' : 'Grade'}</span>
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
  bipolar,
  format,
  onChange,
}: SliderControlProps) {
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
        <div className="range-track" aria-hidden="true">
          {bipolar && <span className="range-center-tick" />}
          <span className="range-fill" style={fillStyle} />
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
