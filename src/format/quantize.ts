/**
 * Non-linear signed-square-root velocity quantization, temperature/salinity encoding,
 * and reversible planar Paeth residual filtering for `.gmocpack` v1 tiles.
 *
 * Per-texel RGBA8 layout (64 x 64 x 4 = 16,384 bytes uncompressed):
 *   R: Eastward velocity u (signed-sqrt, 128 === exact 0.0, range 1..255)
 *   G: Northward velocity v (signed-sqrt, 128 === exact 0.0, range 1..255)
 *   B: Potential temperature T linearly mapped from [tMin, tMax] -> [0..255]
 *   A: Salinity S linearly mapped from [sMin, sMax] -> [1..255]; 0 === strictly LAND / BELOW SEAFLOOR
 */

import { GMOC_TILE_SIZE } from "./morton.js";

export interface QuantizationParams {
  readonly vMax: number;
  readonly tMin: number;
  readonly tMax: number;
  readonly sMin: number;
  readonly sMax: number;
}

export interface DecodedOceanSample {
  readonly u: number;
  readonly v: number;
  readonly speed: number;
  readonly tempC: number;
  readonly salinityPsu: number;
  readonly isWet: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

/**
 * Signed-square-root velocity encoder matching WGSL/GLSL shaders bit-for-bit.
 * `0.0` encodes to exact `128`. Output is strictly in `[1..255]`.
 */
export function encodeVelocity(val: number, vMax: number): number {
  if (!(vMax > 0) || !Number.isFinite(val)) return 128;
  const norm = clamp(val / vMax, -1, 1);
  const s = Math.sign(norm) * Math.sqrt(Math.abs(norm));
  return Math.max(1, Math.min(255, Math.round(s * 127 + 128)));
}

/** Signed-square-root velocity decoder matching WGSL/GLSL shaders. */
export function decodeVelocity(q: number, vMax: number): number {
  const s = (q - 128) / 127;
  return Math.sign(s) * s * s * vMax;
}

/** Linearly encode temperature in [tMin, tMax] to [0..255]. */
export function encodeTemperature(tempC: number, tMin: number, tMax: number): number {
  if (!Number.isFinite(tempC) || tMax <= tMin) return 0;
  const norm = clamp((tempC - tMin) / (tMax - tMin), 0, 1);
  return Math.round(norm * 255);
}

/** Linearly decode temperature from [0..255] back to [tMin, tMax]. */
export function decodeTemperature(q: number, tMin: number, tMax: number): number {
  return tMin + (clamp(q, 0, 255) / 255) * (tMax - tMin);
}

/**
 * Linearly encode salinity for a WET cell in [sMin, sMax] to [1..255].
 * Value 0 is strictly reserved for the land / below-seafloor mask.
 */
export function encodeSalinityWet(salinityPsu: number, sMin: number, sMax: number): number {
  if (!Number.isFinite(salinityPsu) || sMax <= sMin) return 128;
  const norm = clamp((salinityPsu - sMin) / (sMax - sMin), 0, 1);
  return 1 + Math.round(norm * 254);
}

/** Decode salinity from [1..255] back to [sMin, sMax] (returns NaN for land A === 0). */
export function decodeSalinity(q: number, sMin: number, sMax: number): number {
  if (q <= 0) return Number.NaN;
  return sMin + ((Math.min(255, q) - 1) / 254) * (sMax - sMin);
}

/** Quantize a single texel directly into an RGBA8 buffer at byte offset `offset`. */
export function writeQuantizedTexel(
  out: Uint8Array,
  offset: number,
  isWet: boolean,
  u: number,
  v: number,
  tempC: number,
  salinityPsu: number,
  params: QuantizationParams,
): void {
  if (!isWet) {
    out[offset] = 128;
    out[offset + 1] = 128;
    out[offset + 2] = 0;
    out[offset + 3] = 0;
    return;
  }
  out[offset] = encodeVelocity(u, params.vMax);
  out[offset + 1] = encodeVelocity(v, params.vMax);
  out[offset + 2] = encodeTemperature(tempC, params.tMin, params.tMax);
  out[offset + 3] = encodeSalinityWet(salinityPsu, params.sMin, params.sMax);
}

/** Decode one RGBA8 texel at byte offset `offset`. */
export function readQuantizedTexel(
  rgba: Uint8Array,
  offset: number,
  params: QuantizationParams,
): DecodedOceanSample {
  const a = rgba[offset + 3]!;
  if (a === 0) {
    return { u: 0, v: 0, speed: 0, tempC: Number.NaN, salinityPsu: Number.NaN, isWet: false };
  }
  const u = decodeVelocity(rgba[offset]!, params.vMax);
  const v = decodeVelocity(rgba[offset + 1]!, params.vMax);
  const tempC = decodeTemperature(rgba[offset + 2]!, params.tMin, params.tMax);
  const salinityPsu = decodeSalinity(a, params.sMin, params.sMax);
  return { u, v, speed: Math.hypot(u, v), tempC, salinityPsu, isWet: true };
}

/**
 * Software bilinear sample of a 64x64 RGBA8 aproned tile matching GPU hardware
 * bilinear filtering (`slotUV = (1 + f * 62) / 64`, texel centers at `i + 0.5`).
 */
export function sampleTileBilinear(
  rgba: Uint8Array,
  fx: number,
  fy: number,
  params: QuantizationParams,
  tileSize = GMOC_TILE_SIZE,
  apron = 1,
): DecodedOceanSample {
  const interior = tileSize - 2 * apron;
  const uTex = apron + clamp(fx, 0, 1) * interior - 0.5;
  const vTex = apron + clamp(fy, 0, 1) * interior - 0.5;
  const x0 = clamp(Math.floor(uTex), 0, tileSize - 1);
  const y0 = clamp(Math.floor(vTex), 0, tileSize - 1);
  const x1 = clamp(x0 + 1, 0, tileSize - 1);
  const y1 = clamp(y0 + 1, 0, tileSize - 1);
  const tx = clamp(uTex - x0, 0, 1);
  const ty = clamp(vTex - y0, 0, 1);

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  const o00 = (y0 * tileSize + x0) * 4;
  const o10 = (y0 * tileSize + x1) * 4;
  const o01 = (y1 * tileSize + x0) * 4;
  const o11 = (y1 * tileSize + x1) * 4;

  const r = rgba[o00]! * w00 + rgba[o10]! * w10 + rgba[o01]! * w01 + rgba[o11]! * w11;
  const g = rgba[o00 + 1]! * w00 + rgba[o10 + 1]! * w10 + rgba[o01 + 1]! * w01 + rgba[o11 + 1]! * w11;
  const b = rgba[o00 + 2]! * w00 + rgba[o10 + 2]! * w10 + rgba[o01 + 2]! * w01 + rgba[o11 + 2]! * w11;
  const a = rgba[o00 + 3]! * w00 + rgba[o10 + 3]! * w10 + rgba[o01 + 3]! * w01 + rgba[o11 + 3]! * w11;

  const isWet = a > 0.5;
  if (!isWet) {
    return { u: 0, v: 0, speed: 0, tempC: Number.NaN, salinityPsu: Number.NaN, isWet: false };
  }
  const u = decodeVelocity(r, params.vMax);
  const v = decodeVelocity(g, params.vMax);
  const tempC = decodeTemperature(b, params.tMin, params.tMax);
  const salinityPsu = decodeSalinity(a, params.sMin, params.sMax);
  return { u, v, speed: Math.hypot(u, v), tempC, salinityPsu, isWet: true };
}

/** Standard PNG Paeth predictor (exact integer arithmetic). */
export function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * Reversibly convert interleaved RGBA8 (`tileSize * tileSize * 4` bytes) into
 * 4 planar Paeth-residual channels for superior `deflate-raw` compression.
 */
export function paethEncodePlanar(
  rgba: Uint8Array,
  tileSize = GMOC_TILE_SIZE,
): Uint8Array {
  const pixels = tileSize * tileSize;
  const expected = pixels * 4;
  if (rgba.byteLength !== expected) {
    throw new Error(`Expected ${expected} RGBA bytes, received ${rgba.byteLength}.`);
  }
  const out = new Uint8Array(expected);
  for (let c = 0; c < 4; c++) {
    const planeBase = c * pixels;
    for (let y = 0; y < tileSize; y++) {
      const rowOffset = y * tileSize;
      for (let x = 0; x < tileSize; x++) {
        const idx = rowOffset + x;
        const val = rgba[idx * 4 + c]!;
        const left = x > 0 ? rgba[(idx - 1) * 4 + c]! : 0;
        const up = y > 0 ? rgba[(idx - tileSize) * 4 + c]! : 0;
        const upLeft = x > 0 && y > 0 ? rgba[(idx - tileSize - 1) * 4 + c]! : 0;
        out[planeBase + idx] = (val - paethPredictor(left, up, upLeft)) & 0xff;
      }
    }
  }
  return out;
}

/**
 * Reversibly reconstruct interleaved RGBA8 (`tileSize * tileSize * 4` bytes) from
 * 4 planar Paeth-residual channels. Bit-for-bit inverse of `paethEncodePlanar`.
 */
export function paethDecodePlanar(
  planar: Uint8Array,
  tileSize = GMOC_TILE_SIZE,
  target?: Uint8Array,
): Uint8Array {
  const pixels = tileSize * tileSize;
  const expected = pixels * 4;
  if (planar.byteLength !== expected) {
    throw new Error(`Expected ${expected} planar bytes, received ${planar.byteLength}.`);
  }
  const out = target && target.byteLength === expected ? target : new Uint8Array(expected);
  for (let c = 0; c < 4; c++) {
    const planeBase = c * pixels;
    for (let y = 0; y < tileSize; y++) {
      const rowOffset = y * tileSize;
      for (let x = 0; x < tileSize; x++) {
        const idx = rowOffset + x;
        const left = x > 0 ? out[(idx - 1) * 4 + c]! : 0;
        const up = y > 0 ? out[(idx - tileSize) * 4 + c]! : 0;
        const upLeft = x > 0 && y > 0 ? out[(idx - tileSize - 1) * 4 + c]! : 0;
        out[idx * 4 + c] = (planar[planeBase + idx]! + paethPredictor(left, up, upLeft)) & 0xff;
      }
    }
  }
  return out;
}
