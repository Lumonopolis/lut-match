import { clamp01 } from './color.js';
import { evaluateLutPoint } from './io.js';
import type { Lut3D, ParsedXmpProfile, XmpProfileOptions } from './types.js';

const ADOBE_Z85_ENCODE =
  "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#";

const ADOBE_Z85_DECODE = new Int16Array(128).fill(-1);
for (let i = 0; i < ADOBE_Z85_ENCODE.length; i++) {
  ADOBE_Z85_DECODE[ADOBE_Z85_ENCODE.charCodeAt(i)] = i;
}

const DNG_RGB_TABLE_TYPE = 1;
const DNG_RGB_TABLE_VERSION = 1;
const DNG_RGB_TABLE_DIMS = 3;
const DNG_MAX_DIVISIONS_3D = 32;
const DNG_MIN_RAW_BYTES = 16 + 2 * 2 * 2 * 3 * 2 + 28;
const DNG_MAX_RAW_BYTES = 16 + DNG_MAX_DIVISIONS_3D * DNG_MAX_DIVISIONS_3D * DNG_MAX_DIVISIONS_3D * 3 * 2 + 28;
const DEFAULT_MAX_INFLATE_BYTES = 16 * 1024 * 1024;
const XML_ILLEGAL_CTRL_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+/g;

// RFC 1321 MD5 shifts and sine table
const MD5_S = [
  7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
  5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
  4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
  6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
] as const;

const MD5_K = new Uint32Array(64);
for (let i = 0; i < 64; i++) {
  MD5_K[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 0x100000000) >>> 0;
}

export function md5HexUpper(data: Uint8Array): string {
  const len = data.length;
  const bitLenLo = (len << 3) >>> 0;
  const bitLenHi = Math.floor(len / 0x20000000) >>> 0;
  const padLen = ((56 - ((len + 1) % 64)) + 64) % 64;
  const totalLen = len + 1 + padLen + 8;
  const buf = new Uint8Array(totalLen);
  buf.set(data);
  buf[len] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(totalLen - 8, bitLenLo, true);
  dv.setUint32(totalLen - 4, bitLenHi, true);

  let a0 = 0x67452301;
  let b0 = 0xefcdab89;
  let c0 = 0x98badcfe;
  let d0 = 0x10325476;
  const m = new Uint32Array(16);

  for (let off = 0; off < totalLen; off += 64) {
    for (let j = 0; j < 16; j++) {
      m[j] = dv.getUint32(off + j * 4, true);
    }
    let a = a0;
    let b = b0;
    let c = c0;
    let d = d0;
    for (let i = 0; i < 64; i++) {
      let f: number;
      let g: number;
      if (i < 16) {
        f = (b & c) | (~b & d);
        g = i;
      } else if (i < 32) {
        f = (d & b) | (~d & c);
        g = (5 * i + 1) & 15;
      } else if (i < 48) {
        f = b ^ c ^ d;
        g = (3 * i + 5) & 15;
      } else {
        f = c ^ (b | ~d);
        g = (7 * i) & 15;
      }
      const tmp = d;
      d = c;
      c = b;
      const sum = (a + f + MD5_K[i]! + m[g]!) >>> 0;
      const s = MD5_S[i]!;
      const rot = ((sum << s) | (sum >>> (32 - s))) >>> 0;
      b = (b + rot) >>> 0;
      a = tmp;
    }
    a0 = (a0 + a) >>> 0;
    b0 = (b0 + b) >>> 0;
    c0 = (c0 + c) >>> 0;
    d0 = (d0 + d) >>> 0;
  }

  const out = new Uint8Array(16);
  const odv = new DataView(out.buffer);
  odv.setUint32(0, a0, true);
  odv.setUint32(4, b0, true);
  odv.setUint32(8, c0, true);
  odv.setUint32(12, d0, true);
  let hex = '';
  for (let i = 0; i < 16; i++) {
    hex += out[i]!.toString(16).padStart(2, '0');
  }
  return hex.toUpperCase();
}

function adler32(data: Uint8Array): number {
  let s1 = 1;
  let s2 = 0;
  const MOD = 65521;
  let i = 0;
  const len = data.length;
  while (i < len) {
    const end = Math.min(i + 5552, len);
    for (; i < end; i++) {
      s1 += data[i]!;
      s2 += s1;
    }
    s1 %= MOD;
    s2 %= MOD;
  }
  return ((s2 << 16) | s1) >>> 0;
}

// RFC 1951 length and distance tables
const LEN_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
] as const;
const LEN_EXTRA = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
] as const;
const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
] as const;
const DIST_EXTRA = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
] as const;
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15] as const;

function reverseBits(code: number, bits: number): number {
  let res = 0;
  for (let i = 0; i < bits; i++) {
    res = (res << 1) | ((code >>> i) & 1);
  }
  return res;
}

// Precompute RFC 1951 fixed Huffman codes (reversed for LSB-first bit packing)
const FIXED_LIT_CODES = new Uint16Array(288);
const FIXED_LIT_BITS = new Uint8Array(288);
for (let i = 0; i <= 143; i++) {
  FIXED_LIT_CODES[i] = reverseBits(0x30 + i, 8);
  FIXED_LIT_BITS[i] = 8;
}
for (let i = 144; i <= 255; i++) {
  FIXED_LIT_CODES[i] = reverseBits(0x190 + (i - 144), 9);
  FIXED_LIT_BITS[i] = 9;
}
for (let i = 256; i <= 279; i++) {
  FIXED_LIT_CODES[i] = reverseBits(i - 256, 7);
  FIXED_LIT_BITS[i] = 7;
}
for (let i = 280; i <= 287; i++) {
  FIXED_LIT_CODES[i] = reverseBits(0xc0 + (i - 280), 8);
  FIXED_LIT_BITS[i] = 8;
}
const FIXED_DIST_CODES = new Uint8Array(30);
for (let i = 0; i < 30; i++) {
  FIXED_DIST_CODES[i] = reverseBits(i, 5);
}

/** Zero-dependency RFC-1950 zlib compressor using LZ77 + RFC-1951 Fixed Huffman. */
export function zlibCompress(input: Uint8Array): Uint8Array {
  const n = input.length;
  const out = new Uint8Array(n + (n >>> 2) + 64);
  let outPos = 0;

  // Zlib header: CMF=0x78 (32K deflate), FLG=0x01 (check bits valid)
  out[outPos++] = 0x78;
  out[outPos++] = 0x01;

  let bitBuf = 0;
  let bitCount = 0;
  const writeBits = (val: number, bits: number): void => {
    bitBuf |= (val & ((1 << bits) - 1)) << bitCount;
    bitCount += bits;
    while (bitCount >= 8) {
      out[outPos++] = bitBuf & 0xff;
      bitBuf >>>= 8;
      bitCount -= 8;
    }
  };

  // Single final block (BFINAL=1), Fixed Huffman (BTYPE=01)
  writeBits(1, 1);
  writeBits(1, 2);

  const HASH_BITS = 15;
  const HASH_SIZE = 1 << HASH_BITS;
  const HASH_MASK = HASH_SIZE - 1;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(32768).fill(-1);
  const hash3 = (pos: number): number =>
    (((input[pos]! << 10) ^ (input[pos + 1]! << 5) ^ input[pos + 2]!) * 2654435761) >>> (32 - HASH_BITS);

  let pos = 0;
  while (pos < n) {
    let bestLen = 0;
    let bestDist = 0;

    if (pos + 2 < n) {
      const h = hash3(pos) & HASH_MASK;
      let cand = head[h]!;
      prev[pos & 32767] = cand;
      head[h] = pos;

      let steps = 0;
      const maxLen = Math.min(258, n - pos);
      const b0 = input[pos]!;
      const b1 = input[pos + 1]!;
      const b2 = input[pos + 2]!;

      while (cand >= 0 && pos - cand <= 32768 && steps < 24) {
        steps++;
        if (
          input[cand] === b0 &&
          input[cand + 1] === b1 &&
          input[cand + 2] === b2
        ) {
          let mLen = 3;
          while (mLen < maxLen && input[cand + mLen] === input[pos + mLen]) {
            mLen++;
          }
          if (mLen > bestLen) {
            bestLen = mLen;
            bestDist = pos - cand;
            if (bestLen >= 64 || bestLen === maxLen) break;
          }
        }
        const nextCand = prev[cand & 32767]!;
        if (nextCand >= cand) break;
        cand = nextCand;
      }
    }

    if (bestLen >= 3) {
      // Emit length symbol
      let lCode = 0;
      for (let k = 28; k >= 0; k--) {
        if (bestLen >= LEN_BASE[k]!) {
          lCode = k;
          break;
        }
      }
      const sym = 257 + lCode;
      writeBits(FIXED_LIT_CODES[sym]!, FIXED_LIT_BITS[sym]!);
      if (LEN_EXTRA[lCode]! > 0) {
        writeBits(bestLen - LEN_BASE[lCode]!, LEN_EXTRA[lCode]!);
      }

      // Emit distance symbol
      let dCode = 0;
      for (let k = 29; k >= 0; k--) {
        if (bestDist >= DIST_BASE[k]!) {
          dCode = k;
          break;
        }
      }
      writeBits(FIXED_DIST_CODES[dCode]!, 5);
      if (DIST_EXTRA[dCode]! > 0) {
        writeBits(bestDist - DIST_BASE[dCode]!, DIST_EXTRA[dCode]!);
      }

      // Insert skipped positions into hash chain
      const endPos = Math.min(pos + bestLen, n - 2);
      for (let p = pos + 1; p < endPos; p++) {
        const h = hash3(p) & HASH_MASK;
        prev[p & 32767] = head[h]!;
        head[h] = p;
      }
      pos += bestLen;
    } else {
      const lit = input[pos]!;
      writeBits(FIXED_LIT_CODES[lit]!, FIXED_LIT_BITS[lit]!);
      pos++;
    }
  }

  // End-of-block symbol 256
  writeBits(FIXED_LIT_CODES[256]!, FIXED_LIT_BITS[256]!);
  if (bitCount > 0) {
    out[outPos++] = bitBuf & 0xff;
  }

  // Big-endian Adler-32 checksum
  const chk = adler32(input);
  out[outPos++] = (chk >>> 24) & 0xff;
  out[outPos++] = (chk >>> 16) & 0xff;
  out[outPos++] = (chk >>> 8) & 0xff;
  out[outPos++] = chk & 0xff;

  return out.subarray(0, outPos);
}

interface HuffTree {
  counts: Int32Array;
  symbols: Uint16Array;
  maxBits: number;
}

function buildHuffTree(lengths: Uint8Array, numSyms: number, allowEmpty = false): HuffTree {
  const maxBits = 15;
  const counts = new Int32Array(maxBits + 1);
  for (let i = 0; i < numSyms; i++) {
    const l = lengths[i]!;
    if (l > maxBits) throw new Error('Invalid Huffman bit length');
    counts[l]!++;
  }
  counts[0] = 0;

  let left = 1;
  let sum = 0;
  const offsets = new Int32Array(maxBits + 1);
  for (let b = 1; b <= maxBits; b++) {
    offsets[b] = sum;
    const c = counts[b]!;
    sum += c;
    left = (left << 1) - c;
    if (left < 0) {
      throw new Error('Oversubscribed Huffman tree');
    }
  }
  if (sum === 0) {
    if (!allowEmpty) throw new Error('Empty Huffman tree');
    return { counts, symbols: new Uint16Array(0), maxBits: 0 };
  }
  if (left > 0 && !(sum === 1 && counts[1] === 1)) {
    throw new Error('Incomplete Huffman tree');
  }

  const symbols = new Uint16Array(sum);
  for (let i = 0; i < numSyms; i++) {
    const l = lengths[i]!;
    if (l > 0) {
      symbols[offsets[l]!++] = i;
    }
  }
  return { counts, symbols, maxBits };
}

const FIXED_LIT_TREE = (() => {
  const lens = new Uint8Array(288);
  lens.fill(8, 0, 144);
  lens.fill(9, 144, 256);
  lens.fill(7, 256, 280);
  lens.fill(8, 280, 288);
  return buildHuffTree(lens, 288);
})();

const FIXED_DIST_TREE = (() => {
  const lens = new Uint8Array(32).fill(5);
  return buildHuffTree(lens, 32);
})();

/** Zero-dependency RFC-1950 zlib decompressor (stored, fixed, and dynamic Huffman). */
export function zlibDecompress(
  zdata: Uint8Array,
  expectedLen?: number,
  maxLen = DEFAULT_MAX_INFLATE_BYTES
): Uint8Array {
  if (zdata.length < 6) {
    throw new Error('Zlib stream too short');
  }
  if (!Number.isInteger(maxLen) || maxLen <= 0) {
    throw new Error('Invalid maxLen for zlibDecompress');
  }
  if (expectedLen !== undefined && expectedLen > maxLen) {
    throw new Error(`Zlib expected length ${expectedLen} exceeds maximum ${maxLen}`);
  }
  const cmf = zdata[0]!;
  const flg = zdata[1]!;
  if ((cmf & 0x0f) !== 8 || ((cmf << 8) | flg) % 31 !== 0 || (flg & 0x20) !== 0) {
    throw new Error('Invalid zlib header');
  }

  let bytePos = 2;
  let bitBuf = 0;
  let bitCount = 0;
  const dataEnd = zdata.length - 4;

  const readBits = (n: number): number => {
    while (bitCount < n) {
      if (bytePos >= dataEnd) throw new Error('Unexpected end of deflate stream');
      bitBuf |= zdata[bytePos++]! << bitCount;
      bitCount += 8;
    }
    const val = bitBuf & ((1 << n) - 1);
    bitBuf >>>= n;
    bitCount -= n;
    return val;
  };

  const decodeSym = (tree: HuffTree): number => {
    let code = 0;
    let first = 0;
    let index = 0;
    for (let len = 1; len <= tree.maxBits; len++) {
      code = (code << 1) | readBits(1);
      const count = tree.counts[len]!;
      if (code - count < first) {
        return tree.symbols[index + (code - first)]!;
      }
      index += count;
      first = (first + count) << 1;
    }
    throw new Error('Invalid Huffman code in deflate stream');
  };

  const cap = Math.min(
    maxLen,
    expectedLen && expectedLen > 0 ? expectedLen : Math.max(256, Math.min(maxLen, zdata.length * 4))
  );
  let out = new Uint8Array(cap);
  let outPos = 0;
  const ensureCap = (need: number): void => {
    if (outPos + need > maxLen) {
      throw new Error(`Decompressed zlib stream exceeds maximum size (${maxLen})`);
    }
    if (outPos + need <= out.length) return;
    let nextCap = Math.max(256, out.length * 2);
    while (nextCap < outPos + need) nextCap *= 2;
    nextCap = Math.min(maxLen, nextCap);
    const grown = new Uint8Array(nextCap);
    grown.set(out.subarray(0, outPos));
    out = grown;
  };

  let bfinal = 0;
  while (!bfinal) {
    bfinal = readBits(1);
    const btype = readBits(2);
    if (btype === 0) {
      bitBuf = 0;
      bitCount = 0;
      if (bytePos + 4 > dataEnd) throw new Error('Truncated stored deflate block');
      const len = zdata[bytePos]! | (zdata[bytePos + 1]! << 8);
      const nlen = zdata[bytePos + 2]! | (zdata[bytePos + 3]! << 8);
      bytePos += 4;
      if (((len ^ 0xffff) & 0xffff) !== nlen) throw new Error('Corrupt stored deflate block');
      if (bytePos + len > dataEnd) throw new Error('Truncated stored deflate payload');
      ensureCap(len);
      out.set(zdata.subarray(bytePos, bytePos + len), outPos);
      bytePos += len;
      outPos += len;
    } else if (btype === 1 || btype === 2) {
      let litTree = FIXED_LIT_TREE;
      let distTree = FIXED_DIST_TREE;
      if (btype === 2) {
        const hlit = readBits(5) + 257;
        const hdist = readBits(5) + 1;
        const hclen = readBits(4) + 4;
        const clLens = new Uint8Array(19);
        for (let i = 0; i < hclen; i++) {
          clLens[CL_ORDER[i]!] = readBits(3);
        }
        const clTree = buildHuffTree(clLens, 19);
        const totalLens = hlit + hdist;
        const allLens = new Uint8Array(totalLens);
        let idx = 0;
        while (idx < totalLens) {
          const sym = decodeSym(clTree);
          if (sym < 16) {
            allLens[idx++] = sym;
          } else if (sym === 16) {
            if (idx === 0) throw new Error('Invalid Huffman repeat');
            const rep = readBits(2) + 3;
            if (idx + rep > totalLens) throw new Error('Huffman code lengths overflow');
            const val = allLens[idx - 1]!;
            for (let k = 0; k < rep; k++) allLens[idx++] = val;
          } else if (sym === 17) {
            const rep = readBits(3) + 3;
            if (idx + rep > totalLens) throw new Error('Huffman code lengths overflow');
            idx += rep;
          } else if (sym === 18) {
            const rep = readBits(7) + 11;
            if (idx + rep > totalLens) throw new Error('Huffman code lengths overflow');
            idx += rep;
          } else {
            throw new Error(`Invalid code length symbol ${sym}`);
          }
        }
        litTree = buildHuffTree(allLens.subarray(0, hlit), hlit);
        distTree = buildHuffTree(allLens.subarray(hlit), hdist, true);
      }

      while (true) {
        const sym = decodeSym(litTree);
        if (sym < 256) {
          ensureCap(1);
          out[outPos++] = sym;
        } else if (sym === 256) {
          break;
        } else {
          const lIdx = sym - 257;
          if (lIdx < 0 || lIdx >= LEN_BASE.length) {
            throw new Error(`Invalid deflate length symbol ${sym}`);
          }
          const length = LEN_BASE[lIdx]! + (LEN_EXTRA[lIdx]! > 0 ? readBits(LEN_EXTRA[lIdx]!) : 0);
          const dIdx = decodeSym(distTree);
          if (dIdx < 0 || dIdx >= DIST_BASE.length) {
            throw new Error(`Invalid deflate distance symbol ${dIdx}`);
          }
          const dist = DIST_BASE[dIdx]! + (DIST_EXTRA[dIdx]! > 0 ? readBits(DIST_EXTRA[dIdx]!) : 0);
          if (dist > outPos) throw new Error('Invalid deflate back-reference');
          ensureCap(length);
          for (let k = 0; k < length; k++) {
            out[outPos] = out[outPos - dist]!;
            outPos++;
          }
        }
      }
    } else {
      throw new Error(`Invalid deflate block type ${btype}`);
    }
  }

  if (bytePos !== dataEnd) {
    throw new Error('Trailing bytes in deflate stream');
  }

  const result = out.subarray(0, outPos);
  const expectedAdler =
    ((zdata[zdata.length - 4]! << 24) |
      (zdata[zdata.length - 3]! << 16) |
      (zdata[zdata.length - 2]! << 8) |
      zdata[zdata.length - 1]!) >>>
    0;
  if (adler32(result) !== expectedAdler) {
    throw new Error('Zlib Adler-32 checksum mismatch');
  }
  return result;
}

export function encodeAdobeZ85(bytes: Uint8Array): string {
  const n = bytes.length;
  const chars: string[] = [];
  for (let off = 0; off < n; off += 4) {
    const rem = Math.min(4, n - off);
    const b0 = bytes[off]!;
    const b1 = rem > 1 ? bytes[off + 1]! : 0;
    const b2 = rem > 2 ? bytes[off + 2]! : 0;
    const b3 = rem > 3 ? bytes[off + 3]! : 0;
    const x0 = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >>> 0;

    const x1 = Math.floor(x0 / 85);
    chars.push(ADOBE_Z85_ENCODE[x0 - x1 * 85]!);
    const x2 = Math.floor(x1 / 85);
    chars.push(ADOBE_Z85_ENCODE[x1 - x2 * 85]!);
    if (rem === 1) break;

    const x3 = Math.floor(x2 / 85);
    chars.push(ADOBE_Z85_ENCODE[x2 - x3 * 85]!);
    if (rem === 2) break;

    const x4 = Math.floor(x3 / 85);
    chars.push(ADOBE_Z85_ENCODE[x3 - x4 * 85]!);
    if (rem === 3) break;

    chars.push(ADOBE_Z85_ENCODE[x4]!);
  }
  return chars.join('');
}

export function decodeAdobeZ85(text: string): Uint8Array {
  const clean = text.replace(/\s+/g, '');
  const n = clean.length;
  if (n % 5 === 1) {
    throw new Error('Invalid Adobe Z85 length');
  }
  const fullChunks = Math.floor(n / 5);
  const tail = n % 5;
  const out = new Uint8Array(fullChunks * 4 + (tail > 0 ? tail - 1 : 0));
  let outPos = 0;

  for (let off = 0; off < n; off += 5) {
    const k = Math.min(5, n - off);
    let val = 0;
    let mul = 1;
    for (let j = 0; j < k; j++) {
      const code = clean.charCodeAt(off + j);
      const digit = code < 128 ? ADOBE_Z85_DECODE[code]! : -1;
      if (digit < 0) {
        throw new Error(`Invalid Adobe Z85 character '${clean[off + j]}'`);
      }
      val += digit * mul;
      mul *= 85;
    }
    const nBytes = k - 1;
    const maxVal = nBytes === 4 ? 0xffffffff : (1 << (nBytes * 8)) - 1;
    if (val > maxVal) {
      throw new Error('Adobe Z85 chunk overflow');
    }
    const u = val >>> 0;
    for (let b = 0; b < nBytes; b++) {
      out[outPos++] = (u >>> (b * 8)) & 0xff;
    }
  }
  return out;
}

function sanitizeXmlText(text: string | undefined, fallback: string): string {
  const cleaned = (text ?? '')
    .replace(XML_ILLEGAL_CTRL_RE, '')
    .replace(/[\r\n]+/g, ' ')
    .trim();
  return cleaned || fallback;
}

function xmlEscape(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function xmlUnescape(text: string): string {
  return text.replace(/&(amp|lt|gt|quot|apos|#\d+|#x[0-9A-Fa-f]+);/g, (_m, tok: string) => {
    switch (tok) {
      case 'amp':
        return '&';
      case 'lt':
        return '<';
      case 'gt':
        return '>';
      case 'quot':
        return '"';
      case 'apos':
        return "'";
      default: {
        const code = tok.startsWith('#x')
          ? parseInt(tok.slice(2), 16)
          : parseInt(tok.slice(1), 10);
        if (!Number.isInteger(code) || code <= 0 || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) {
          throw new Error(`Invalid XML character reference &${tok};`);
        }
        return String.fromCodePoint(code);
      }
    }
  });
}

function buildDngRgbTableRaw(lut: Lut3D): Uint8Array {
  const div = DNG_MAX_DIVISIONS_3D;
  const nopValue = new Uint16Array(div);
  for (let i = 0; i < div; i++) {
    nopValue[i] = Math.floor((i * 0xffff + (div >> 1)) / (div - 1));
  }

  const totalBytes = 16 + div * div * div * 3 * 2 + 12 + 16;
  const buf = new Uint8Array(totalBytes);
  const dv = new DataView(buf.buffer);
  let pos = 0;

  dv.setUint32(pos, DNG_RGB_TABLE_TYPE, true); pos += 4;
  dv.setUint32(pos, DNG_RGB_TABLE_VERSION, true); pos += 4;
  dv.setUint32(pos, DNG_RGB_TABLE_DIMS, true); pos += 4;
  dv.setUint32(pos, div, true); pos += 4;

  const invDiv = 1.0 / (div - 1);
  const rgb: [number, number, number] = [0, 0, 0];
  for (let r = 0; r < div; r++) {
    const fr = r * invDiv;
    const nopR = nopValue[r]!;
    for (let g = 0; g < div; g++) {
      const fg = g * invDiv;
      const nopG = nopValue[g]!;
      for (let b = 0; b < div; b++) {
        evaluateLutPoint(lut, fr, fg, b * invDiv, rgb);
        const sr = Math.floor(clamp01(rgb[0]) * 65535.0 + 0.5);
        const sg = Math.floor(clamp01(rgb[1]) * 65535.0 + 0.5);
        const sb = Math.floor(clamp01(rgb[2]) * 65535.0 + 0.5);
        dv.setUint16(pos, (sr - nopR) & 0xffff, true); pos += 2;
        dv.setUint16(pos, (sg - nopG) & 0xffff, true); pos += 2;
        dv.setUint16(pos, (sb - nopValue[b]!) & 0xffff, true); pos += 2;
      }
    }
  }

  // Footer: primaries_sRGB=0, gamma_sRGB=1, gamut_clip=0, fMinAmount=0.0, fMaxAmount=2.0
  dv.setUint32(pos, 0, true); pos += 4;
  dv.setUint32(pos, 1, true); pos += 4;
  dv.setUint32(pos, 0, true); pos += 4;
  dv.setFloat64(pos, 0.0, true); pos += 8;
  dv.setFloat64(pos, 2.0, true); pos += 8;

  return buf;
}

/**
 * Serialize a 3D LUT as a spec-exact Adobe Lightroom / Camera Raw Creative Profile (.xmp)
 * embedding a 32x32x32 DNG dng_rgb_table (sRGB primaries & gamma).
 */
export function serializeXmpProfile(lut: Lut3D, options: XmpProfileOptions = {}): string {
  const title = sanitizeXmlText(options.title ?? lut.title, 'lut-match');
  const shortName = sanitizeXmlText(options.shortName ?? title, title);
  const group = sanitizeXmlText(options.group, 'lut-match');
  const description = sanitizeXmlText(options.description ?? 'Generated by lut-match', '');

  const raw = buildDngRgbTableRaw(lut);
  const tableId = md5HexUpper(raw);
  const uuidBytes = new TextEncoder().encode(`lut-match:${tableId}:${title}`);
  const uuid = md5HexUpper(uuidBytes);

  const zstream = zlibCompress(raw);
  const binary = new Uint8Array(4 + zstream.length);
  const bdv = new DataView(binary.buffer);
  bdv.setUint32(0, raw.length, true);
  binary.set(zstream, 4);
  const encodedTable = encodeAdobeZ85(binary);

  const eTitle = xmlEscape(title);
  const eShort = xmlEscape(shortName);
  const eGroup = xmlEscape(group);
  const eDesc = xmlEscape(description);

  return [
    '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000">',
    ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">',
    '  <rdf:Description rdf:about=""',
    '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"',
    '    crs:PresetType="Look"',
    '    crs:Cluster=""',
    `    crs:UUID="${uuid}"`,
    '    crs:SupportsAmount="True"',
    '    crs:SupportsColor="True"',
    '    crs:SupportsMonochrome="False"',
    '    crs:SupportsHighDynamicRange="True"',
    '    crs:SupportsNormalDynamicRange="True"',
    '    crs:SupportsSceneReferred="True"',
    '    crs:SupportsOutputReferred="True"',
    '    crs:RequiresRGBTables="True"',
    '    crs:CameraModelRestriction=""',
    '    crs:Copyright=""',
    '    crs:ContactInfo=""',
    '    crs:Version="15.0"',
    '    crs:ProcessVersion="11.0"',
    `    crs:RGBTable="${tableId}"`,
    '    crs:RGBTableAmount="1.000000"',
    `    crs:Table_${tableId}="${encodedTable}">`,
    '   <crs:Name>',
    '    <rdf:Alt>',
    `     <rdf:li xml:lang="x-default">${eTitle}</rdf:li>`,
    '    </rdf:Alt>',
    '   </crs:Name>',
    '   <crs:ShortName>',
    '    <rdf:Alt>',
    `     <rdf:li xml:lang="x-default">${eShort}</rdf:li>`,
    '    </rdf:Alt>',
    '   </crs:ShortName>',
    '   <crs:SortName>',
    '    <rdf:Alt>',
    `     <rdf:li xml:lang="x-default">${eTitle}</rdf:li>`,
    '    </rdf:Alt>',
    '   </crs:SortName>',
    '   <crs:Group>',
    '    <rdf:Alt>',
    `     <rdf:li xml:lang="x-default">${eGroup}</rdf:li>`,
    '    </rdf:Alt>',
    '   </crs:Group>',
    '   <crs:Description>',
    '    <rdf:Alt>',
    `     <rdf:li xml:lang="x-default">${eDesc}</rdf:li>`,
    '    </rdf:Alt>',
    '   </crs:Description>',
    '  </rdf:Description>',
    ' </rdf:RDF>',
    '</x:xmpmeta>',
    '',
  ].join('\n');
}

/** Parse an Adobe Lightroom / Camera Raw Creative Profile (.xmp) containing an embedded dng_rgb_table. */
export function parseXmpProfile(xml: string): ParsedXmpProfile {
  const idMatch = xml.match(/crs:RGBTable\s*=\s*(?:"([0-9A-Fa-f]{32})"|'([0-9A-Fa-f]{32})')/);
  if (!idMatch) {
    throw new Error('Missing crs:RGBTable fingerprint in XMP profile');
  }
  const tableId = (idMatch[1] ?? idMatch[2]!).toUpperCase();
  const tableRe = new RegExp(`crs:Table_${tableId}\\s*=\\s*(?:"([^"]+)"|'([^']+)')`, 'i');
  const tableMatch = xml.match(tableRe);
  if (!tableMatch) {
    throw new Error(`Missing crs:Table_${tableId} payload in XMP profile`);
  }

  const binary = decodeAdobeZ85(tableMatch[1] ?? tableMatch[2]!);
  if (binary.length < 10) {
    throw new Error('Truncated RGBTable binary stream');
  }
  const bdv = new DataView(binary.buffer, binary.byteOffset, binary.byteLength);
  const expectedSize = bdv.getUint32(0, true);
  if (expectedSize < DNG_MIN_RAW_BYTES || expectedSize > DNG_MAX_RAW_BYTES) {
    throw new Error(
      `RGBTable declared size ${expectedSize} out of bounds [${DNG_MIN_RAW_BYTES}, ${DNG_MAX_RAW_BYTES}]`
    );
  }
  const raw = zlibDecompress(binary.subarray(4), expectedSize, DNG_MAX_RAW_BYTES);
  if (raw.length !== expectedSize) {
    throw new Error(`RGBTable size mismatch: expected ${expectedSize}, got ${raw.length}`);
  }
  const computedId = md5HexUpper(raw);
  if (computedId !== tableId) {
    throw new Error(`RGBTable MD5 mismatch: expected ${tableId}, got ${computedId}`);
  }

  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const btt = dv.getUint32(0, true);
  const ver = dv.getUint32(4, true);
  const dims = dv.getUint32(8, true);
  const div = dv.getUint32(12, true);
  if (btt !== DNG_RGB_TABLE_TYPE || ver !== DNG_RGB_TABLE_VERSION || dims !== DNG_RGB_TABLE_DIMS) {
    throw new Error(`Unsupported RGBTable header (${btt}, ${ver}, ${dims})`);
  }
  if (div < 2 || div > DNG_MAX_DIVISIONS_3D) {
    throw new Error(`Invalid RGBTable divisions ${div}`);
  }
  const payloadBytes = div * div * div * 3 * 2;
  const expectedRaw = 16 + payloadBytes + 12 + 16;
  if (raw.length !== expectedRaw) {
    throw new Error(`RGBTable length mismatch: expected ${expectedRaw}, got ${raw.length}`);
  }

  const footerOff = 16 + payloadBytes;
  const primaries = dv.getUint32(footerOff, true);
  const gamma = dv.getUint32(footerOff + 4, true);
  const gamutClip = dv.getUint32(footerOff + 8, true);
  const minAmt = dv.getFloat64(footerOff + 12, true);
  const maxAmt = dv.getFloat64(footerOff + 20, true);
  if (primaries >= 5 || gamma >= 5 || gamutClip >= 2) {
    throw new Error(`Invalid RGBTable footer enums (${primaries}, ${gamma}, ${gamutClip})`);
  }
  if (!Number.isFinite(minAmt) || !Number.isFinite(maxAmt) || minAmt < 0 || minAmt > 1 || maxAmt < 1) {
    throw new Error(`Invalid RGBTable amount range [${minAmt}, ${maxAmt}]`);
  }
  if (primaries !== 0 || gamma !== 1) {
    throw new Error(
      `Unsupported RGBTable color space (primaries=${primaries}, gamma=${gamma}); expected sRGB (0, 1)`
    );
  }

  const nopValue = new Uint16Array(div);
  for (let i = 0; i < div; i++) {
    nopValue[i] = Math.floor((i * 0xffff + (div >> 1)) / (div - 1));
  }

  const out = new Float32Array(div * div * div * 3);
  let pos = 16;
  const inv65535 = 1.0 / 65535.0;
  for (let r = 0; r < div; r++) {
    const nopR = nopValue[r]!;
    for (let g = 0; g < div; g++) {
      const nopG = nopValue[g]!;
      for (let b = 0; b < div; b++) {
        const dr = dv.getUint16(pos, true); pos += 2;
        const dg = dv.getUint16(pos, true); pos += 2;
        const db = dv.getUint16(pos, true); pos += 2;
        const sr = (dr + nopR) & 0xffff;
        const sg = (dg + nopG) & 0xffff;
        const sb = (db + nopValue[b]!) & 0xffff;
        const dstIdx = ((b * div + g) * div + r) * 3;
        out[dstIdx] = sr * inv65535;
        out[dstIdx + 1] = sg * inv65535;
        out[dstIdx + 2] = sb * inv65535;
      }
    }
  }

  const extractAlt = (tag: string, fallback: string): string => {
    const m = xml.match(new RegExp(`<crs:${tag}>[\\s\\S]*?<rdf:li[^>]*>([\\s\\S]*?)</rdf:li>[\\s\\S]*?</crs:${tag}>`));
    return m ? xmlUnescape(m[1]!.trim()) : fallback;
  };

  return {
    title: extractAlt('Name', 'Imported XMP'),
    group: extractAlt('Group', 'lut-match'),
    tableId,
    divisions: div,
    data: out,
  };
}
