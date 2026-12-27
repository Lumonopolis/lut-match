import { useCallback, useEffect, useRef, useState, type MutableRefObject, type ReactNode } from 'react';
import { applyLutCpu, type ImageDataLike, type Lut3D } from 'lut-match-core';
import type { VideoSourceTrack } from '../samples';
import {
  LoopIcon,
  PauseIcon,
  PlayIcon,
} from './Icons';

interface ViewportProps {
  source: ImageDataLike;
  videoSources?: readonly VideoSourceTrack[];
  lut: Lut3D;
  splitPos: number;
  onSplitChange: (pos: number) => void;
  comparingOriginal: boolean;
  onDropFile: (file: File) => void;
  onFitVideoFrame?: (frame: ImageDataLike) => void;
  onScopeFrame?: (frame: ImageDataLike) => void;
  getCurrentFrameRef?: MutableRefObject<(() => ImageDataLike) | null>;
  overlay?: ReactNode;
  attribution?: string;
  look: string;
  message: string;
}

const f32Buf = new Float32Array(1);
const u32Buf = new Uint32Array(f32Buf.buffer);

function floatToHalf(val: number): number {
  f32Buf[0] = val;
  const x = u32Buf[0]!;
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = (x >> 13) & 0x3ff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = ((x & 0x7fffff) | 0x800000) >> (1 - exp + 13);
    return sign | mant;
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | mant;
}

const VERT_SRC = `#version 300 es
in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAG_3D_SRC = `#version 300 es
precision highp float;
precision highp sampler3D;

uniform sampler2D uSource;
uniform sampler3D uLut;
uniform float uLutSize;
uniform float uSplit;
uniform int uShowOriginal;

in vec2 vUv;
out vec4 fragColor;

void main() {
  vec2 texUv = vec2(vUv.x, 1.0 - vUv.y);
  vec4 src = texture(uSource, texUv);
  if (uShowOriginal == 1 || vUv.x < uSplit) {
    fragColor = vec4(src.rgb, 1.0);
    return;
  }
  vec3 uvw = (clamp(src.rgb, 0.0, 1.0) * (uLutSize - 1.0) + 0.5) / uLutSize;
  vec3 graded = texture(uLut, uvw).rgb;
  fragColor = vec4(graded, 1.0);
}`;

const VERT_FALLBACK_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAG_ATLAS_SRC = `
precision highp float;
uniform sampler2D uSource;
uniform sampler2D uAtlas;
uniform float uLutSize;
uniform float uSplit;
uniform int uShowOriginal;
varying vec2 vUv;

vec3 sampleAtlas(vec3 rgb) {
  float n = uLutSize;
  float slice = clamp(rgb.b, 0.0, 1.0) * (n - 1.0);
  float b0 = floor(slice);
  float b1 = min(n - 1.0, b0 + 1.0);
  float f = slice - b0;

  float uR = (clamp(rgb.r, 0.0, 1.0) * (n - 1.0) + 0.5) / (n * n);
  float vG = (clamp(rgb.g, 0.0, 1.0) * (n - 1.0) + 0.5) / n;

  vec3 c0 = texture2D(uAtlas, vec2(b0 / n + uR, vG)).rgb;
  vec3 c1 = texture2D(uAtlas, vec2(b1 / n + uR, vG)).rgb;
  return mix(c0, c1, f);
}

void main() {
  vec2 texUv = vec2(vUv.x, 1.0 - vUv.y);
  vec4 src = texture2D(uSource, texUv);
  if (uShowOriginal == 1 || vUv.x < uSplit) {
    gl_FragColor = vec4(src.rgb, 1.0);
    return;
  }
  gl_FragColor = vec4(sampleAtlas(src.rgb), 1.0);
}`;

interface GlState {
  mode: 'webgl2' | 'webgl1-atlas';
  gl: WebGL2RenderingContext | WebGLRenderingContext;
  program: WebGLProgram;
  quadBuffer: WebGLBuffer | null;
  srcTex: WebGLTexture;
  lutTex: WebGLTexture;
  maxTexSize: number;
  uSource: WebGLUniformLocation | null;
  uLut: WebGLUniformLocation | null;
  uLutSize: WebGLUniformLocation | null;
  uSplit: WebGLUniformLocation | null;
  uShowOriginal: WebGLUniformLocation | null;
}

function compileShader(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  type: number,
  source: string
): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string
): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function cleanupGlState(state: GlState | null): void {
  if (!state) return;
  const { gl, srcTex, lutTex, quadBuffer, program } = state;
  gl.deleteTexture(srcTex);
  gl.deleteTexture(lutTex);
  if (quadBuffer) gl.deleteBuffer(quadBuffer);
  gl.deleteProgram(program);
}

function initGl(canvas: HTMLCanvasElement): GlState | null {
  const gl2 = canvas.getContext('webgl2', {
    antialias: false,
    alpha: false,
    preserveDrawingBuffer: true,
  });
  if (gl2) {
    const prog = createProgram(gl2, VERT_SRC, FRAG_3D_SRC);
    if (prog) {
      const quad = gl2.createBuffer();
      gl2.bindBuffer(gl2.ARRAY_BUFFER, quad);
      gl2.bufferData(
        gl2.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
        gl2.STATIC_DRAW
      );
      const loc = gl2.getAttribLocation(prog, 'aPos');
      gl2.enableVertexAttribArray(loc);
      gl2.vertexAttribPointer(loc, 2, gl2.FLOAT, false, 0, 0);

      const srcTex = gl2.createTexture();
      const lutTex = gl2.createTexture();
      if (srcTex && lutTex) {
        return {
          mode: 'webgl2',
          gl: gl2,
          program: prog,
          quadBuffer: quad,
          srcTex,
          lutTex,
          maxTexSize: Number(gl2.getParameter(gl2.MAX_TEXTURE_SIZE)) || 4096,
          uSource: gl2.getUniformLocation(prog, 'uSource'),
          uLut: gl2.getUniformLocation(prog, 'uLut'),
          uLutSize: gl2.getUniformLocation(prog, 'uLutSize'),
          uSplit: gl2.getUniformLocation(prog, 'uSplit'),
          uShowOriginal: gl2.getUniformLocation(prog, 'uShowOriginal'),
        };
      }
      if (srcTex) gl2.deleteTexture(srcTex);
      if (lutTex) gl2.deleteTexture(lutTex);
      if (quad) gl2.deleteBuffer(quad);
      gl2.deleteProgram(prog);
    }
    return null;
  }

  const gl1 = canvas.getContext('webgl', {
    antialias: false,
    alpha: false,
    preserveDrawingBuffer: true,
  });
  if (gl1) {
    const prog = createProgram(gl1, VERT_FALLBACK_SRC, FRAG_ATLAS_SRC);
    if (prog) {
      const quad = gl1.createBuffer();
      gl1.bindBuffer(gl1.ARRAY_BUFFER, quad);
      gl1.bufferData(
        gl1.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
        gl1.STATIC_DRAW
      );
      const loc = gl1.getAttribLocation(prog, 'aPos');
      gl1.enableVertexAttribArray(loc);
      gl1.vertexAttribPointer(loc, 2, gl1.FLOAT, false, 0, 0);

      const srcTex = gl1.createTexture();
      const lutTex = gl1.createTexture();
      if (srcTex && lutTex) {
        return {
          mode: 'webgl1-atlas',
          gl: gl1,
          program: prog,
          quadBuffer: quad,
          srcTex,
          lutTex,
          maxTexSize: Number(gl1.getParameter(gl1.MAX_TEXTURE_SIZE)) || 4096,
          uSource: gl1.getUniformLocation(prog, 'uSource'),
          uLut: gl1.getUniformLocation(prog, 'uAtlas'),
          uLutSize: gl1.getUniformLocation(prog, 'uLutSize'),
          uSplit: gl1.getUniformLocation(prog, 'uSplit'),
          uShowOriginal: gl1.getUniformLocation(prog, 'uShowOriginal'),
        };
      }
      if (srcTex) gl1.deleteTexture(srcTex);
      if (lutTex) gl1.deleteTexture(lutTex);
      if (quad) gl1.deleteBuffer(quad);
      gl1.deleteProgram(prog);
    }
  }

  return null;
}

function toRgbaBytes(img: ImageDataLike): Uint8Array {
  if (img.data instanceof Uint8Array || img.data instanceof Uint8ClampedArray) {
    return new Uint8Array(img.data.buffer, img.data.byteOffset, img.width * img.height * 4);
  }
  const out = new Uint8Array(img.width * img.height * 4);
  for (let i = 0; i < out.length; i++) {
    const v = img.data[i] ?? 0;
    out[i] = v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255);
  }
  return out;
}

function formatTimecode(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00.0';
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

export function Viewport({
  source,
  videoSources,
  lut,
  splitPos,
  onSplitChange,
  comparingOriginal,
  onDropFile,
  onFitVideoFrame,
  onScopeFrame,
  getCurrentFrameRef,
  overlay,
  attribution, look, message,
}: ViewportProps) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const scratchCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);
  const glMaxTexSizeRef = useRef<number | null>(null);

  const [draggingOver, setDraggingOver] = useState(false);
  const [useCpuCanvas, setUseCpuCanvas] = useState(false);
  const [glRestoreTick, setGlRestoreTick] = useState(0);
  const [frameBox, setFrameBox] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [videoReady, setVideoReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [looping, setLooping] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number } | null>(null);
  const draggingSplitRef = useRef(false);

  const isVideo = Boolean(videoSources && videoSources.length > 0);
  const videoKey = videoSources?.map((v) => v.src).join('|') ?? '';

  // Keep latest render parameters in refs so the 60 fps rAF loop never drops or rebinds
  const renderParamsRef = useRef({ lut, splitPos, comparingOriginal, source });
  renderParamsRef.current = { lut, splitPos, comparingOriginal, source };

  const captureVideoImage = useCallback(
    (maxDim = 1280): ImageDataLike | null => {
      const video = videoRef.current;
      if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
        return null;
      }
      const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
      const w = Math.max(1, Math.round(video.videoWidth * scale));
      const h = Math.max(1, Math.round(video.videoHeight * scale));
      let sc = scratchCanvasRef.current;
      if (!sc) {
        sc = document.createElement('canvas');
        scratchCanvasRef.current = sc;
      }
      if (sc.width !== w || sc.height !== h) {
        sc.width = w;
        sc.height = h;
      }
      const ctx = sc.getContext('2d', { willReadFrequently: true });
      if (!ctx) return null;
      ctx.drawImage(video, 0, 0, w, h);
      const data = ctx.getImageData(0, 0, w, h).data;
      return { width: w, height: h, data: new Uint8ClampedArray(data) };
    },
    []
  );

  useEffect(() => {
    if (!getCurrentFrameRef) return;
    getCurrentFrameRef.current = () => {
      if (isVideo) {
        const cap = captureVideoImage(1920);
        if (cap) return cap;
      }
      return renderParamsRef.current.source;
    };
    return () => {
      getCurrentFrameRef.current = null;
    };
  }, [getCurrentFrameRef, isVideo, captureVideoImage]);

  const drawFrameNow = useCallback((useLiveVideo: boolean) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const state = glStateRef.current;
    const { lut: curLut, splitPos: curSplit, comparingOriginal: curOrig, source: curSrc } =
      renderParamsRef.current;
    const video = videoRef.current;
    const canSampleVideo =
      useLiveVideo && video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0;

    if (state) {
      const { gl, program, srcTex, lutTex } = state;
      if (canSampleVideo) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, srcTex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
      }

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(program);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.uniform1i(state.uSource, 0);

      gl.activeTexture(gl.TEXTURE1);
      if (state.mode === 'webgl2') {
        gl.bindTexture((gl as WebGL2RenderingContext).TEXTURE_3D, lutTex);
      } else {
        gl.bindTexture(gl.TEXTURE_2D, lutTex);
      }
      gl.uniform1i(state.uLut, 1);

      gl.uniform1f(state.uLutSize, curLut.size);
      gl.uniform1f(state.uSplit, curSplit);
      gl.uniform1i(state.uShowOriginal, curOrig ? 1 : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const activeImg = canSampleVideo ? captureVideoImage(960) ?? curSrc : curSrc;
    if (canvas.width !== activeImg.width || canvas.height !== activeImg.height) {
      canvas.width = activeImg.width;
      canvas.height = activeImg.height;
    }
    const srcBytes = toRgbaBytes(activeImg);
    if (curOrig) {
      ctx.putImageData(
        new ImageData(new Uint8ClampedArray(srcBytes), activeImg.width, activeImg.height),
        0,
        0
      );
      return;
    }
    const graded = applyLutCpu(activeImg, curLut);
    const out = new Uint8ClampedArray(srcBytes);
    const splitCol = Math.round(curSplit * activeImg.width);
    const gradedBytes = graded.data as Uint8ClampedArray;
    for (let y = 0; y < activeImg.height; y++) {
      for (let x = splitCol; x < activeImg.width; x++) {
        const p = (y * activeImg.width + x) * 4;
        out[p] = gradedBytes[p]!;
        out[p + 1] = gradedBytes[p + 1]!;
        out[p + 2] = gradedBytes[p + 2]!;
      }
    }
    ctx.putImageData(new ImageData(out, activeImg.width, activeImg.height), 0, 0);
  }, [captureVideoImage]);

  useEffect(() => {
    const el = frameRef.current;
    if (!el) return;
    const measure = () => {
      const style = getComputedStyle(el);
      const padX = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
      const padY = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
      setFrameBox({
        w: Math.max(0, el.clientWidth - padX),
        h: Math.max(0, el.clientHeight - padY),
      });
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || useCpuCanvas) return;

    const onContextLost = (e: Event) => {
      e.preventDefault();
      cleanupGlState(glStateRef.current);
      glStateRef.current = null;
    };
    const onContextRestored = () => {
      setGlRestoreTick((t) => t + 1);
    };
    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);

    if (!glStateRef.current) {
      const state = initGl(canvas);
      glStateRef.current = state;
      if (frameRef.current) frameRef.current.dataset.renderer = state?.mode ?? "cpu";
      if (!state) {
        setUseCpuCanvas(true);
      } else if (state.mode === 'webgl1-atlas') {
        glMaxTexSizeRef.current = state.maxTexSize;
        const curSize = renderParamsRef.current.lut.size;
        if (curSize * curSize > state.maxTexSize) {
          cleanupGlState(state);
          glStateRef.current = null;
          setUseCpuCanvas(true);
        }
      }
    }
    return () => {
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      cleanupGlState(glStateRef.current);
      glStateRef.current = null;
    };
  }, [useCpuCanvas, glRestoreTick]);

  useEffect(() => {
    const state = glStateRef.current;
    if (state && state.mode === 'webgl1-atlas' && lut.size * lut.size > state.maxTexSize) {
      cleanupGlState(state);
      glStateRef.current = null;
      setUseCpuCanvas(true);
    } else if (
      useCpuCanvas &&
      glMaxTexSizeRef.current !== null &&
      lut.size * lut.size <= glMaxTexSizeRef.current
    ) {
      setUseCpuCanvas(false);
    }
  }, [lut.size, useCpuCanvas]);

  // Upload static source image (or poster while video loads)
  useEffect(() => {
    const canvas = canvasRef.current;
    const state = glStateRef.current;
    if (!canvas) return;

    canvas.width = source.width;
    canvas.height = source.height;

    if (!state) return;
    const { gl, srcTex } = state;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      source.width,
      source.height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      toRgbaBytes(source)
    );
  }, [source, useCpuCanvas, glRestoreTick]);

  // Upload 3D LUT texture whenever lut changes (< 0.4 ms on GPU)
  useEffect(() => {
    const state = glStateRef.current;
    if (!state) return;

    const size = lut.size;
    if (state.mode === 'webgl1-atlas' && size * size > state.maxTexSize) return;
    const count = size * size * size;
    if (state.mode === 'webgl2') {
      const gl2 = state.gl as WebGL2RenderingContext;
      const rgba16 = new Uint16Array(count * 4);
      const data = lut.data;
      const oneHalf = floatToHalf(1);
      for (let i = 0; i < count; i++) {
        const s = i * 3;
        const d = i * 4;
        rgba16[d] = floatToHalf(data[s]!);
        rgba16[d + 1] = floatToHalf(data[s + 1]!);
        rgba16[d + 2] = floatToHalf(data[s + 2]!);
        rgba16[d + 3] = oneHalf;
      }

      gl2.activeTexture(gl2.TEXTURE1);
      gl2.bindTexture(gl2.TEXTURE_3D, state.lutTex);
      gl2.pixelStorei(gl2.UNPACK_ALIGNMENT, 1);
      gl2.texParameteri(gl2.TEXTURE_3D, gl2.TEXTURE_MIN_FILTER, gl2.LINEAR);
      gl2.texParameteri(gl2.TEXTURE_3D, gl2.TEXTURE_MAG_FILTER, gl2.LINEAR);
      gl2.texParameteri(gl2.TEXTURE_3D, gl2.TEXTURE_WRAP_S, gl2.CLAMP_TO_EDGE);
      gl2.texParameteri(gl2.TEXTURE_3D, gl2.TEXTURE_WRAP_T, gl2.CLAMP_TO_EDGE);
      gl2.texParameteri(gl2.TEXTURE_3D, gl2.TEXTURE_WRAP_R, gl2.CLAMP_TO_EDGE);
      gl2.texImage3D(
        gl2.TEXTURE_3D,
        0,
        gl2.RGBA16F,
        size,
        size,
        size,
        0,
        gl2.RGBA,
        gl2.HALF_FLOAT,
        rgba16
      );
    } else {
      const gl1 = state.gl as WebGLRenderingContext;
      const atlasW = size * size;
      const atlasH = size;
      const rgba8 = new Uint8Array(atlasW * atlasH * 4);
      const data = lut.data;
      for (let b = 0; b < size; b++) {
        for (let g = 0; g < size; g++) {
          for (let r = 0; r < size; r++) {
            const srcIdx = ((b * size + g) * size + r) * 3;
            const x = b * size + r;
            const dstIdx = (g * atlasW + x) * 4;
            rgba8[dstIdx] = Math.round((data[srcIdx] ?? 0) * 255);
            rgba8[dstIdx + 1] = Math.round((data[srcIdx + 1] ?? 0) * 255);
            rgba8[dstIdx + 2] = Math.round((data[srcIdx + 2] ?? 0) * 255);
            rgba8[dstIdx + 3] = 255;
          }
        }
      }
      gl1.activeTexture(gl1.TEXTURE1);
      gl1.bindTexture(gl1.TEXTURE_2D, state.lutTex);
      gl1.pixelStorei(gl1.UNPACK_ALIGNMENT, 1);
      gl1.texParameteri(gl1.TEXTURE_2D, gl1.TEXTURE_MIN_FILTER, gl1.LINEAR);
      gl1.texParameteri(gl1.TEXTURE_2D, gl1.TEXTURE_MAG_FILTER, gl1.LINEAR);
      gl1.texParameteri(gl1.TEXTURE_2D, gl1.TEXTURE_WRAP_S, gl1.CLAMP_TO_EDGE);
      gl1.texParameteri(gl1.TEXTURE_2D, gl1.TEXTURE_WRAP_T, gl1.CLAMP_TO_EDGE);
      gl1.texImage2D(
        gl1.TEXTURE_2D,
        0,
        gl1.RGBA,
        atlasW,
        atlasH,
        0,
        gl1.RGBA,
        gl1.UNSIGNED_BYTE,
        rgba8
      );
    }
  }, [lut, useCpuCanvas, glRestoreTick]);

  // Redraw immediately on any still / LUT / split / original change
  useEffect(() => {
    drawFrameNow(isVideo && videoReady);
  }, [source, lut, splitPos, comparingOriginal, useCpuCanvas, glRestoreTick, isVideo, videoReady, drawFrameNow]);

  // Manage hidden <video> element lifecycle & 60 fps WebGL2 loop
  useEffect(() => {
    setVideoReady(false);
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setVideoDims(null);

    if (!isVideo) return;
    const video = videoRef.current;
    if (!video) return;

    let active = true;
    video.muted = true;
    video.loop = looping;
    video.playsInline = true;
    video.load();

    const onLoadedMeta = () => {
      if (!active) return;
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        setVideoDims({ w: video.videoWidth, h: video.videoHeight });
      }
      if (Number.isFinite(video.duration)) setDuration(video.duration);
    };
    const onLoadedData = () => {
      if (!active) return;
      setVideoReady(true);
      drawFrameNow(true);
      const frame = captureVideoImage(192);
      if (frame) onScopeFrame?.(frame);
      void video.play().catch(() => {
        if (active) setPlaying(false);
      });
    };
    const onPlay = () => {
      if (active) setPlaying(true);
    };
    const onPause = () => {
      if (active) setPlaying(false);
    };
    const onSeeked = () => {
      if (!active) return;
      setCurrentTime(video.currentTime);
      drawFrameNow(true);
      if (onScopeFrame) {
        const small = captureVideoImage(192);
        if (small) onScopeFrame(small);
      }
    };
    const onTimeUpdate = () => {
      if (active) setCurrentTime(video.currentTime);
    };

    video.addEventListener('loadedmetadata', onLoadedMeta);
    video.addEventListener('loadeddata', onLoadedData);
    video.addEventListener('play', onPlay);
    video.addEventListener('pause', onPause);
    video.addEventListener('seeked', onSeeked);
    video.addEventListener('timeupdate', onTimeUpdate);

    return () => {
      active = false;
      video.pause();
      video.removeEventListener('loadedmetadata', onLoadedMeta);
      video.removeEventListener('loadeddata', onLoadedData);
      video.removeEventListener('play', onPlay);
      video.removeEventListener('pause', onPause);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('timeupdate', onTimeUpdate);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isVideo, videoKey]);

  useEffect(() => {
    const video = videoRef.current;
    if (video) video.loop = looping;
  }, [looping]);

  // 60 fps requestAnimationFrame upload while playing + throttled ~12 fps scope sample
  useEffect(() => {
    if (!isVideo || !playing) return;
    let rafId = 0;
    let lastScopeMs = 0;
    const tick = (now: number) => {
      drawFrameNow(true);
      if (onScopeFrame && now - lastScopeMs > 85) {
        lastScopeMs = now;
        const frame = captureVideoImage(192);
        if (frame) onScopeFrame(frame);
        if (videoRef.current) setCurrentTime(videoRef.current.currentTime);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isVideo, playing, drawFrameNow, onScopeFrame, captureVideoImage]);

  const togglePlay = useCallback(() => {
    const video = videoRef.current;
    if (!video || !isVideo) return;
    if (video.paused) {
      void video.play().catch(() => setPlaying(false));
    } else {
      video.pause();
    }
  }, [isVideo]);

  useEffect(() => {
    if (!isVideo) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isVideo, togglePlay]);

  function updateSplitFromClientX(clientX: number) {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    onSplitChange(next);
  }

  function seek(time: number) {
    if (!videoRef.current || !duration || !Number.isFinite(time)) return;
    videoRef.current.currentTime = Math.max(0, Math.min(duration, time));
    setCurrentTime(videoRef.current.currentTime);
  }

  function scrub(e: React.PointerEvent<HTMLDivElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    seek((e.clientX - r.left) / r.width * duration);
  }

  const dispW = isVideo && videoDims ? videoDims.w : source.width;
  const dispH = isVideo && videoDims ? videoDims.h : source.height;
  let wrapStyle: { width?: number; height?: number } | undefined;
  if (frameBox.w > 0 && frameBox.h > 0 && dispW > 2 && dispH > 2) {
    const scale = Math.min(frameBox.w / dispW, frameBox.h / dispH);
    wrapStyle = {
      width: Math.max(1, Math.floor(dispW * scale)),
      height: Math.max(1, Math.floor(dispH * scale)),
    };
  }

  return (
    <div
      className="viewport-column"
      onDragOver={(e) => {
        e.preventDefault();
        setDraggingOver(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDraggingOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDraggingOver(false);
        const file = e.dataTransfer.files?.[0];
        if (
          file &&
          (file.type.startsWith('image/') ||
            file.type.startsWith('video/') ||
            /\.(png|jpe?g|webp|avif|mp4|m4v|webm|mov|mkv)$/i.test(file.name))
        ) {
          onDropFile(file);
        }
      }}
    >
      {isVideo && (
        <video
          key={videoKey}
          ref={videoRef}
          className="sr-only-video"
          muted
          playsInline
          loop={looping}
          preload="auto"
        >
          {videoSources!.map((track) => (
            <source key={track.src} src={track.src} type={track.type} />
          ))}
        </video>
      )}

      <div className="mask">
        <div className="legends mono">
          <span>{(comparingOriginal || splitPos > 0) && 'Source'}</span>
          {!comparingOriginal && splitPos < 1 && <span>Graded · {look}</span>}
        </div>
        <div ref={frameRef} id="screen" className="viewport-frame">
          <div className="viewport-stage-box" style={wrapStyle}>
            <div
              ref={wrapRef}
              className="viewport-canvas-wrap"
              role="slider" aria-label="Before and after split" tabIndex={0}
              aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(splitPos * 100)}
              onDoubleClick={() => onSplitChange(.5)}
              onKeyDown={e => {
                const step = e.shiftKey ? .1 : .02;
                const next: Record<string, number> = {
                  ArrowLeft: splitPos - step, ArrowRight: splitPos + step, Home: 0, End: 1,
                };
                if (next[e.key] === undefined) return;
                e.preventDefault();
                onSplitChange(Math.max(0, Math.min(1, next[e.key]!)));
              }}
              onPointerDown={(e) => {
                if (!e.isPrimary || e.button !== 0) return;
                draggingSplitRef.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
                updateSplitFromClientX(e.clientX);
              }}
              onPointerMove={(e) => {
                if (!draggingSplitRef.current || !e.currentTarget.hasPointerCapture(e.pointerId)) return;
                updateSplitFromClientX(e.clientX);
              }}
              onPointerUp={(e) => {
                draggingSplitRef.current = false;
                if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                  e.currentTarget.releasePointerCapture(e.pointerId);
                }
              }}
              onPointerCancel={() => {
                draggingSplitRef.current = false;
              }}
            >
              <canvas
                key={useCpuCanvas ? 'cpu-2d' : 'webgl'}
                ref={canvasRef}
                className="viewport-canvas"
                aria-label="Color grading preview"
              />
              {!comparingOriginal && splitPos > 0 && splitPos < 1 &&
                <i className="wipe" style={{ left: splitPos * 100 + '%' }} />}
            </div>
            {overlay}
          </div>
          {draggingOver && <div className="drop-overlay">Drop image or video</div>}
        </div>
        <div className="credit">
          <span>{attribution}</span>
          {!isVideo && (
            <output id="message" className="mono still-message" aria-live="polite" title={message}>
              {message}
            </output>
          )}
        </div>
      </div>
      {isVideo && (
        <div className="transport" role="region" aria-label="Playback">
          <button className="leader" id="play" aria-pressed={playing} aria-label={playing ? 'Pause video' : 'Play video'}
            disabled={!videoReady} title="Play or pause (Space)" onClick={togglePlay}>
            {playing ? <PauseIcon /> : <PlayIcon />}
          </button>
          <span className="timecode mono">{formatTimecode(currentTime)}
            <span> / {duration.toFixed(1)}</span>
          </span>
          <button className="leader" id="loop" aria-label="Loop video" aria-pressed={looping}
            onClick={() => setLooping(v => !v)}><LoopIcon /></button>
          <div className="transport-film">
            <div id="scrub" role="slider" aria-label="Video timeline" tabIndex={0}
              aria-valuemin={0} aria-valuemax={duration} aria-valuenow={Math.min(currentTime, duration)}
              aria-valuetext={formatTimecode(currentTime)}
              onPointerDown={e => {
                if (e.isPrimary && e.button === 0) {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  scrub(e);
                }
              }}
              onPointerMove={e => { if (e.currentTarget.hasPointerCapture(e.pointerId)) scrub(e); }}
              onKeyDown={e => {
                const step = e.shiftKey ? 1 : .02;
                const next: Record<string, number> = {
                  ArrowRight: currentTime + step, ArrowLeft: currentTime - step, Home: 0, End: duration,
                };
                if (next[e.key] === undefined) return;
                e.preventDefault();
                seek(next[e.key]!);
              }}>
              <i className="progress" style={{ width: (duration ? currentTime / duration * 100 : 0) + '%' }}>
                <i className="cue" />
              </i>
            </div>
            <output id="message" className="mono" aria-live="polite" title={message}>{message}</output>
          </div>
          {onFitVideoFrame && <button id="fit" className="leader" disabled={!videoReady}
            onClick={() => {
              const frame = captureVideoImage(960);
              if (frame) onFitVideoFrame(frame);
            }}>Fit this frame</button>}
        </div>
      )}
    </div>
  );
}
