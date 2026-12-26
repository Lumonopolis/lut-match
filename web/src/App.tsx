import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  applyLutCpu,
  generateHaldClut,
  isIdentityTrim,
  serializeCube,
  serializeXmpProfile,
  type ColoristTrim,
  type IdtName,
  type ImageDataLike,
  type LutSize,
  type TransferMode,
} from 'lut-match-core';
import { Viewport } from './components/Viewport';
import { Scopes, type ScopeMode } from './components/Scopes';
import { StepTablet, TrimPanel } from './components/TrimPanel';
import { useGrade } from './useGrade';
import { Cinex, FilmStrip, IdtField } from './components/Film';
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
  { value: 'srgb', label: 'sRGB / DISPLAY' },
  { value: 'rec709', label: 'REC709' },
  { value: 'apple-log', label: 'APPLE LOG' },
  { value: 'slog3', label: 'S-LOG3' },
  { value: 'vlog', label: 'V-LOG' },
  { value: 'clog3', label: 'C-LOG3' },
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
  const [showScopes, setShowScopes] = useState(true);
  const [scopeMode, setScopeMode] = useState<ScopeMode>('vectorscope');
  const [saved, setSaved] = useState('');
  const [message, setMessage] = useState('');
  const timeout = useRef(0);
  const notify = useCallback((text: string | null) => {
    clearTimeout(timeout.current);
    setMessage(text ?? '');
    if (text) timeout.current = window.setTimeout(() => setMessage(''), 2500);
  }, []);
  const save = useCallback((blob: Blob, filename: string) => {
    triggerDownload(blob, filename);
    setSaved(filename);
    notify('Saved ' + filename);
  }, [notify]);

  useEffect(() => {
    const clear = () => notify('');
    const advance = (event: MouseEvent) => {
      if (!(event.target instanceof Element)) return;
      event.target.closest('.leader')?.animate(
        [{ transform: 'translateX(-3px)' }, { transform: 'translateX(0)' }], { duration: 120, easing: 'ease-out' });
    };
    document.addEventListener('pointerdown', clear, true);
    document.addEventListener('dragenter', clear, true);
    document.addEventListener('keydown', clear, true);
    document.addEventListener('click', advance, true);
    return () => {
      clearTimeout(timeout.current);
      document.removeEventListener('pointerdown', clear, true);
      document.removeEventListener('dragenter', clear, true);
      document.removeEventListener('keydown', clear, true);
      document.removeEventListener('click', advance, true);
    };
  }, [notify]);

  const sourceInputRef = useRef<HTMLInputElement | null>(null);
  const refInputRef = useRef<HTMLInputElement | null>(null);
  const getCurrentFrameRef = useRef<(() => ImageDataLike) | null>(null);
  const mountedRef = useRef(true);
  const uploadGenRef = useRef(0);
  const customObjectUrlRef = useRef<string | null>(null);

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
        notify(err instanceof Error ? err.message : 'Failed to load samples');
      });
    return () => {
      active = false;
    };
  }, []);

  // Reset live video scope buffer when switching source
  useEffect(() => {
    setLiveScopeSource(null);
  }, [sourceAsset.id]);

  const options = useMemo(() => ({
    source: sourceAsset.image,
    references: (references.length ? references : [LOADING_ASSET]).map(ref => ref.image),
    size: gridSize, skinProtect, highlightRolloff, shadowLift, smoothness, mode, idt,
    title: 'lut-match ' + sourceAsset.label,
  }), [sourceAsset, references, gridSize, skinProtect, highlightRolloff, shadowLift, smoothness, mode, idt]);
  const { lut, strip, fitting, fitMs, revision } = useGrade(options, strength, trim, railTab === 'match');
  const inversionCount = lut.diagnostics?.inversionCount ?? 0;
  const busy = fitting || sourceAsset === LOADING_ASSET;
  useEffect(() => {
    Object.assign(window, { __lutStats: {
      ready: !busy, revision, source: sourceAsset.id, references: references.map(r => r.id),
      idt, mode, gridSize, strength, trim, splitPos, inversionCount, fitMs, cinexReady: strip.length === 7,
    } });
  }, [busy, revision, sourceAsset.id, references, idt, mode, gridSize, strength, trim,
    splitPos, inversionCount, fitMs, strip]);

  const handleSelectSource = useCallback(
    (sample: SampleAsset) => {
      uploadGenRef.current += 1;
      setSourceAsset(sample);
      if (sample.defaultIdt) {
        setIdt(sample.defaultIdt);
      }
      if (sample.recommendedRefId) {
        const match = refPresets.find((r) => r.id === sample.recommendedRefId);
        if (match) setReferences(prev => prev.length > 1 ? prev : [match]);
      }
    },
    [refPresets]
  );

  const handleLoadSourceFile = useCallback(async (file: File) => {
    const gen = ++uploadGenRef.current;
    try {
      notify(null);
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
    } catch (err) {
      if (!mountedRef.current || gen !== uploadGenRef.current) return;
      notify(err instanceof Error ? err.message : 'Failed to load source media');
    }
  }, []);

  const handleFitVideoFrame = useCallback((frame: ImageDataLike) => {
    notify('Fitting current frame');
    setSourceAsset((prev) => ({
      ...prev,
      image: frame,
    }));
  }, []);

  const handleAddReferenceFiles = useCallback(async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    try {
      notify(null);
      const decoded: RefEntry[] = [];
      for (const file of Array.from(files).slice(0, MAX_REFS)) {
        const asset = await decodeImageFile(file, 640);
        decoded.push({ ...asset, isCustom: true });
      }
      setReferences((prev) => [...prev, ...decoded].slice(0, MAX_REFS));
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Failed to load reference image');
    }
  }, []);

  const handleTogglePresetRef = useCallback((preset: RefEntry) => {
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
    save(blob, `${slug}.cube`);
  }, [lut, slug]);

  const handleDownloadXmp = useCallback(() => {
    const activeLook = references[0]?.label ?? 'Film Look';
    const xml = serializeXmpProfile(lut, {
      title: `${activeLook} (${idt})`,
      group: 'lut-match',
      description: `Fitted by lut-match (${mode}, ${idt})`,
    });
    const blob = new Blob([xml], { type: 'application/rdf+xml;charset=utf-8' });
    save(blob, `${slug}.xmp`);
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
      if (blob) save(blob, `lut-match-hald8-${idt}.png`);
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
      if (blob) save(blob, `graded-${sourceAsset.id}.png`);
    }, 'image/png');
  }, [lut, sourceAsset]);

  const ffmpegSnippet = `ffmpeg -i input.mp4 -vf "lut3d=file=${slug}.cube:interp=tetrahedral" -c:a copy graded.mp4`;

  const handleCopyFfmpeg = useCallback(() => {
    if (!navigator.clipboard?.writeText) {
      notify('Clipboard copy is unavailable in this browser context');
      return;
    }
    void navigator.clipboard
      .writeText(ffmpegSnippet)
      .then(() => {
        notify('FFmpeg command copied');
      })
      .catch(() => {
        notify('Clipboard copy was blocked by browser permissions');
      });
  }, [ffmpegSnippet]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === '\\' && !e.repeat) {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
        setHoldingKey(true);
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
  }, []);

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

  const look = references.length === 1 ? references[0]!.label : 'Pool ' + references.length + ' / 5';
  const tabs: RailTab[] = ['match', 'trim', 'export'];
  return (
    <main id="room" aria-busy={busy}>
      <input
        id="source-file" ref={sourceInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,video/mp4,video/webm,video/quicktime"
        hidden
        aria-label="Upload source image or video"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleLoadSourceFile(file);
          e.target.value = '';
        }}
      />
      <input
        id="look-files" ref={refInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        hidden
        aria-label="Upload reference stills"
        onChange={(e) => {
          void handleAddReferenceFiles(e.target.files);
          e.target.value = '';
        }}
      />

      <section className="projection" aria-label="Grading room">
        <header>
          <h1>lut-match</h1>
          <button className="leader" id="bypass" aria-pressed={showOriginal} title="Show source (hold backslash)"
            onClick={() => setComparingOriginal(v => !v)}>Source</button>
          <button className="leader" id="wipe" aria-pressed={splitActive && !showOriginal}
            onClick={toggleSplitView}>Wipe</button>
          <button className="leader" id="scopes" aria-pressed={showScopes}
            onClick={() => setShowScopes(v => !v)}>Scopes</button>
          <button className="leader" id="quick-xmp" disabled={busy} onClick={handleDownloadXmp}>.xmp</button>
          <button className="leader primary" id="quick-cube" disabled={busy} onClick={handleDownloadCube}>.cube {gridSize}³</button>
        </header>
        <Viewport source={sourceAsset.image} videoSources={sourceAsset.videoSources}
          lut={lut} splitPos={splitPos} look={look} message={message}
          onSplitChange={pos => { setComparingOriginal(false); setSplitPos(pos); }}
          comparingOriginal={showOriginal} onDropFile={handleLoadSourceFile}
          onFitVideoFrame={sourceAsset.kind === 'video' ? handleFitVideoFrame : undefined}
          onScopeFrame={setLiveScopeSource} getCurrentFrameRef={getCurrentFrameRef}
          attribution={sourceAsset.attribution || references.find(r => !r.isCustom) && refPresets[0]?.attribution}
        />
        <FilmStrip name="sources" frames={allSources} selected={[sourceAsset.id]}
          onSelect={handleSelectSource} onAdd={() => sourceInputRef.current?.click()} />
        <FilmStrip name="looks" frames={[...refPresets, ...customRefs]} selected={references.map(r => r.id)}
          onSelect={handleTogglePresetRef} onAdd={() => refInputRef.current?.click()} />
      </section>

      <aside id="desk" aria-label="Timing desk">
        <div className="row" role="tablist" aria-label="Grading section" onKeyDown={e => {
          if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
          e.preventDefault();
          const next = (tabs.indexOf(railTab) + (e.key === 'ArrowRight' ? 1 : 2)) % 3;
          setRailTab(tabs[next]!);
          e.currentTarget.querySelectorAll('button')[next]?.focus();
        }}>
          {tabs.map(id => <button key={id} role="tab" id={'tab-' + id} data-tab={id}
            className="leader" aria-selected={railTab === id} aria-controls="desk-panel"
            tabIndex={railTab === id ? 0 : -1} onClick={() => setRailTab(id)}>
            {id}{id === 'trim' && trimDirty && <i className="modified" />}
          </button>)}
        </div>
        <div id="desk-panel" role="tabpanel" aria-labelledby={'tab-' + railTab}>
          {railTab === 'match' && <section className="match">
            <div className="row" role="group" aria-label="Transfer mode">
              {(['balanced', 'creative'] as const).map(m =>
                <button key={m} className="leader" data-mode={m} aria-pressed={mode === m}
                  onClick={() => setMode(m)}>{m}</button>)}
            </div>
            <IdtField options={IDT_OPTIONS} value={idt} onChange={setIdt} />
            <Cinex source={scopeInput} luts={strip} value={strength} onChange={setStrength} />
            <StepTablet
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
            <StepTablet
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
            <StepTablet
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
            <StepTablet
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
          </section>}
          {railTab === 'trim' && <TrimPanel trim={trim} onChange={setTrim} onReset={() => setTrim(EMPTY_TRIM)} />}
          {railTab === 'export' && <section className="export">
            <div className="row" role="group" aria-label="LUT grid size">
              {([17, 33, 65] as const).map(size => <button key={size} data-grid={size}
                className="leader" aria-pressed={gridSize === size} onClick={() => setGridSize(size)}>{size}³</button>)}
            </div>
            <div className="exports">
              <button className="leader" id="exp-cube" disabled={busy} onClick={handleDownloadCube}>.cube</button>
              <button className="leader" id="exp-xmp" disabled={busy} onClick={handleDownloadXmp}>Lightroom .xmp</button>
            </div>
            <div className="receipt"><output id="saved" className="mono" hidden={!saved}>SAVED {saved}</output></div>
            <div className="exports">
              <button className="leader" id="exp-hald" disabled={busy} onClick={handleDownloadHald}>Hald PNG</button>
              <button className="leader" id="exp-frame" disabled={busy} onClick={handleDownloadFrame}>Graded frame PNG</button>
            </div>
            <button className="leader" id="copy-ffmpeg" onClick={handleCopyFfmpeg}>Copy FFmpeg</button>
            <code className="mono">{ffmpegSnippet}</code>
          </section>}
        </div>
        {showScopes && <Scopes source={scopeInput} lut={lut} comparingOriginal={showOriginal}
          mode={scopeMode} onModeChange={setScopeMode} inversionCount={inversionCount}
          fitting={busy} fitMs={fitMs} />}
      </aside>
    </main>
  );
}
