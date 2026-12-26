import { fitLut, type FitLutOptions } from 'lut-match-core';

let options: FitLutOptions;
self.onmessage = ({ data }: MessageEvent<{ options?: FitLutOptions; strength: number }>) => {
  if (data.options) options = data.options;
  const lut = fitLut({ ...options, strength: data.strength });
  self.postMessage(lut, { transfer: [lut.data.buffer] });
};
