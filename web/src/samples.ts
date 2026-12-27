import type { ChartTargetName, IdtName, ImageDataLike } from 'lut-match-core';

export interface VideoSourceTrack {
  src: string;
  type: string;
}

export interface SampleAsset {
  id: string;
  label: string;
  badge?: string;
  image: ImageDataLike;
  previewUrl: string;
  kind?: 'image' | 'video';
  videoSources?: readonly VideoSourceTrack[];
  defaultIdt?: IdtName;
  recommendedRefId?: string;
  isChart?: boolean;
  defaultChartTarget?: Exclude<ChartTargetName, 'custom'>;
  attribution?: string;
  objectUrl?: string;
}

export interface SampleSpec {
  id: string;
  label: string;
  badge?: string;
  path: string;
  kind?: 'image' | 'video';
  videoPaths?: readonly { path: string; type: string }[];
  defaultIdt?: IdtName;
  recommendedRefId?: string;
  isChart?: boolean;
  defaultChartTarget?: Exclude<ChartTargetName, 'custom'>;
  attribution?: string;
}

const BASE = import.meta.env.BASE_URL ?? '/';
const TOS_ATTRIBUTION = 'Tears of Steel · Blender Foundation · CC BY 3.0';
const LYON_ATTRIBUTION = 'Gretag-Macbeth ColorChecker · Richard F. Lyon · Public Domain';
const CC_SLOG_ATTRIBUTION = 'ColorChecker100423 (PD, Wikimedia) · simulated Sony S-Log3 encode';

function assetUrl(relPath: string): string {
  return `${BASE.replace(/\/$/, '')}/${relPath.replace(/^\//, '')}`;
}

export const SOURCE_SAMPLE_SPECS: readonly SampleSpec[] = [
  {
    id: 'src-cinema-video',
    label: 'Bridge Clip',
    badge: 'MP4',
    path: 'samples/src-cinema-bridge.jpg',
    kind: 'video',
    videoPaths: [
      { path: 'samples/cinema-bridge.mp4', type: 'video/mp4' },
      { path: 'samples/cinema-bridge.webm', type: 'video/webm' },
    ],
    defaultIdt: 'srgb',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'src-cinema-portrait',
    label: 'Close-Up',
    path: 'samples/src-cinema-portrait.jpg',
    kind: 'image',
    defaultIdt: 'srgb',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'src-slog3-bridge',
    label: 'S-Log3 Flat',
    badge: 'LOG',
    path: 'samples/src-slog3-bridge.jpg',
    kind: 'image',
    defaultIdt: 'slog3',
    recommendedRefId: 'ref-kodak-2383-cinema',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'src-bcam-bridge',
    label: 'B-Cam Shift',
    badge: 'B-CAM',
    path: 'samples/src-bcam-bridge.jpg',
    kind: 'image',
    defaultIdt: 'srgb',
    recommendedRefId: 'ref-acam-bridge',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'src-chart-portrait',
    label: 'Portrait CC',
    badge: 'CHART',
    path: 'samples/src-chart-portrait.jpg',
    kind: 'image',
    defaultIdt: 'srgb',
    isChart: true,
    defaultChartTarget: 'classic-pre2014',
    attribution: LYON_ATTRIBUTION,
  },
  {
    id: 'src-chart-slog3',
    label: 'Chart S-Log3',
    badge: 'LOG',
    path: 'samples/src-chart-slog3.jpg',
    kind: 'image',
    defaultIdt: 'slog3',
    isChart: true,
    defaultChartTarget: 'classic-2014',
    attribution: CC_SLOG_ATTRIBUTION,
  },
];

export const REFERENCE_PRESET_SPECS: readonly SampleSpec[] = [
  {
    id: 'ref-steel-noir',
    label: 'Steel Noir',
    path: 'samples/ref-steel-noir.jpg',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'ref-kodak-2383-cinema',
    label: 'Kodak 2383',
    path: 'samples/ref-kodak-2383-cinema.jpg',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'ref-golden-cinema',
    label: 'Golden Cinema',
    path: 'samples/ref-golden-cinema.jpg',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'ref-tungsten-lab',
    label: 'Tungsten Lab',
    path: 'samples/ref-tungsten-lab.jpg',
    attribution: TOS_ATTRIBUTION,
  },
  {
    id: 'ref-acam-bridge',
    label: 'A-Cam Match',
    badge: 'A-CAM',
    path: 'samples/ref-acam-bridge.jpg',
    attribution: TOS_ATTRIBUTION,
  },
];

async function decodeUrlAsset(spec: SampleSpec): Promise<SampleAsset> {
  const url = assetUrl(spec.path);
  const img = new Image();
  img.decoding = 'async';
  img.src = url;
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`Failed to load sample ${spec.label}`));
  });

  const width = img.naturalWidth;
  const height = img.naturalHeight;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable');
  ctx.drawImage(img, 0, 0, width, height);
  const imgData = ctx.getImageData(0, 0, width, height);

  return {
    id: spec.id,
    label: spec.label,
    badge: spec.badge,
    image: { width, height, data: new Uint8ClampedArray(imgData.data) },
    previewUrl: url,
    kind: spec.kind ?? 'image',
    videoSources: spec.videoPaths?.map((v) => ({ src: assetUrl(v.path), type: v.type })),
    defaultIdt: spec.defaultIdt,
    recommendedRefId: spec.recommendedRefId,
    isChart: spec.isChart,
    defaultChartTarget: spec.defaultChartTarget,
    attribution: spec.attribution,
  };
}

export async function loadSourceSamples(): Promise<SampleAsset[]> {
  return Promise.all(SOURCE_SAMPLE_SPECS.map(decodeUrlAsset));
}

export async function loadReferencePresets(): Promise<SampleAsset[]> {
  return Promise.all(REFERENCE_PRESET_SPECS.map(decodeUrlAsset));
}
