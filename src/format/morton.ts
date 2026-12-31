/**
 * 2D Morton (Z-order) curve encoding, tile keys, and aproned equirectangular
 * quadtree geometry for `.gmocpack` v1.
 *
 * Spatial grid per zoom level z:
 *   tilesX = 2 << z  (2, 4, 8, 16, 32 for z = 0..4)
 *   tilesY = 1 << z  (1, 2, 4, 8, 16 for z = 0..4)
 *
 * Tile dimensions:
 *   64 x 64 texels = 62 x 62 unique interior cells + 1-texel overlap apron on all 4 sides.
 *   x = 0 starts at -180 deg lon, y = 0 starts at +90 deg lat (North).
 */

export const GMOC_TILE_SIZE = 64;
export const GMOC_TILE_APRON = 1;
export const GMOC_TILE_INTERIOR = GMOC_TILE_SIZE - 2 * GMOC_TILE_APRON; // 62
export const GMOC_MAX_SUPPORTED_ZOOM = 4;

export interface TileCoord {
  readonly z: number;
  readonly x: number;
  readonly y: number;
}

export interface TileKeyParts extends TileCoord {
  readonly t: number;
}

export function tilesXForZoom(z: number): number {
  return 2 << z;
}

export function tilesYForZoom(z: number): number {
  return 1 << z;
}

/** Spread 8 low bits of v into even bit positions (0, 2, 4, ..., 14). */
function part1By1(v: number): number {
  let x = v & 0xff;
  x = (x | (x << 4)) & 0x0f0f;
  x = (x | (x << 2)) & 0x3333;
  x = (x | (x << 1)) & 0x5555;
  return x;
}

/** Compact even bit positions back into an 8-bit integer. */
function compact1By1(v: number): number {
  let x = v & 0x5555;
  x = (x | (x >> 1)) & 0x3333;
  x = (x | (x >> 2)) & 0x0f0f;
  x = (x | (x >> 4)) & 0x00ff;
  return x;
}

/** Interleave 2D coordinates (x, y) in [0..255] into a 16-bit Morton Z-order index. */
export function morton2D(x: number, y: number): number {
  return (part1By1(x) | (part1By1(y) << 1)) & 0xffff;
}

/** Decode a 16-bit Morton Z-order index back into [x, y]. */
export function decodeMorton2D(code: number): [number, number] {
  return [compact1By1(code), compact1By1(code >>> 1)];
}

/**
 * Pack (t, z, x, y) into the canonical 32-bit unsigned `.gmocpack` directory key:
 *   tileKey = (t << 20) | (z << 16) | morton2D(x, y)
 */
export function encodeTileKey(t: number, z: number, x: number, y: number): number {
  return ((((t & 0xfff) << 20) | ((z & 0xf) << 16) | (morton2D(x, y) & 0xffff)) >>> 0);
}

/** Unpack a canonical 32-bit unsigned `.gmocpack` tileKey into { t, z, x, y }. */
export function decodeTileKey(tileKey: number): TileKeyParts {
  const u = tileKey >>> 0;
  const t = (u >>> 20) & 0xfff;
  const z = (u >>> 16) & 0xf;
  const [x, y] = decodeMorton2D(u & 0xffff);
  return { t, z, x, y };
}

/**
 * Payload sort comparator implementing disk layout order: (z, t, morton2D(x, y)).
 * Keeps all LOD 0 tiles together at payload start and spatially adjacent tiles
 * contiguous within each (z, t) slice for HTTP Range coalescing.
 */
export function comparePayloadOrder(a: TileKeyParts, b: TileKeyParts): number {
  if (a.z !== b.z) return a.z - b.z;
  if (a.t !== b.t) return a.t - b.t;
  return morton2D(a.x, a.y) - morton2D(b.x, b.y);
}

/** Wrap longitude in degrees into [-180, 180). */
export function wrapLonDeg(lonDeg: number): number {
  let wrapped = ((lonDeg + 180) % 360 + 360) % 360 - 180;
  if (wrapped === -180 && lonDeg > 0) wrapped = -180;
  return wrapped;
}

/** Wrap longitude in radians into [-PI, PI). */
export function wrapLonRad(lonRad: number): number {
  const twoPi = Math.PI * 2;
  return ((((lonRad + Math.PI) % twoPi) + twoPi) % twoPi) - Math.PI;
}

/** Geographic bounds of tile (z, x, y) in degrees. */
export interface TileGeoBounds {
  readonly lonMinDeg: number;
  readonly lonMaxDeg: number;
  readonly latMinDeg: number;
  readonly latMaxDeg: number;
  readonly lonCenterDeg: number;
  readonly latCenterDeg: number;
}

export function tileGeoBounds(z: number, x: number, y: number): TileGeoBounds {
  const tx = tilesXForZoom(z);
  const ty = tilesYForZoom(z);
  const lonSpan = 360 / tx;
  const latSpan = 180 / ty;
  const lonMinDeg = -180 + x * lonSpan;
  const lonMaxDeg = lonMinDeg + lonSpan;
  const latMaxDeg = 90 - y * latSpan;
  const latMinDeg = latMaxDeg - latSpan;
  return {
    lonMinDeg,
    lonMaxDeg,
    latMinDeg,
    latMaxDeg,
    lonCenterDeg: 0.5 * (lonMinDeg + lonMaxDeg),
    latCenterDeg: 0.5 * (latMinDeg + latMaxDeg),
  };
}

/**
 * Exact geographic center (lonDeg, latDeg) of texel (tx, ty) in [0..63]x[0..63]
 * inside an aproned 64x64 tile (z, x, y).
 * Horizontally wraps across +/-180 deg; vertically clamps at the poles.
 */
export function apronTexelLonLat(
  z: number,
  x: number,
  y: number,
  tx: number,
  ty: number,
  tileSize = GMOC_TILE_SIZE,
  apron = GMOC_TILE_APRON,
): { lonDeg: number; latDeg: number; gx: number; gy: number } {
  const interior = tileSize - 2 * apron;
  const globalW = tilesXForZoom(z) * interior;
  const globalH = tilesYForZoom(z) * interior;
  const rawGx = x * interior + (tx - apron);
  const rawGy = y * interior + (ty - apron);
  const gx = ((rawGx % globalW) + globalW) % globalW;
  const gy = Math.max(0, Math.min(globalH - 1, rawGy));
  const lonDeg = ((gx + 0.5) / globalW) * 360 - 180;
  const latDeg = 90 - ((gy + 0.5) / globalH) * 180;
  return { lonDeg, latDeg, gx, gy };
}

/**
 * Exact GPU slot UV inside a 64x64 aproned tile for local tile fraction (fx, fy) in [0, 1].
 * Maps [0, 1] -> [1/64, 63/64] so hardware bilinear filtering blends 50/50 across tile borders
 * with zero seams.
 */
export function apronSlotUV(
  fx: number,
  fy: number,
  tileSize = GMOC_TILE_SIZE,
  apron = GMOC_TILE_APRON,
): [number, number] {
  const interior = tileSize - 2 * apron;
  return [(apron + fx * interior) / tileSize, (apron + fy * interior) / tileSize];
}
