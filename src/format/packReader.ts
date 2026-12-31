/**
 * Pure binary reader/writer and HTTP Range coalescer for `.gmocpack` v1 archives.
 *
 * Little-Endian 64-byte fixed header:
 *   0..8   Magic "GMOCPK01" (8 B ASCII)
 *   8..10  version u16 (1)
 *   10..12 flags u16 (bit 0 = planar Paeth filter, bit 1 = deflate-raw)
 *   12..14 tileSize u16 (64)
 *   14..16 apron u16 (1)
 *   16     maxZoom u8
 *   17     reserved u8 (0)
 *   18..20 timestepCount u16
 *   20..24 depthMeters f32
 *   24..28 vMax f32
 *   28..32 tMin f32
 *   32..36 tMax f32
 *   36..40 sMin f32
 *   40..44 sMax f32
 *   44..52 dirOffset u64
 *   52..56 dirLength u32
 *   56..60 entryCount u32
 *   60..64 reserved padding (4 B)
 *
 * Compact Directory Table at `dirOffset` (`entryCount * 16` bytes, sorted ascending by `tileKey`):
 *   0..4   tileKey u32 = (t << 20) | (z << 16) | morton2D(x, y)
 *   4..8   byteOffset u32 (relative to payload start = dirOffset + dirLength)
 *   8..12  byteLength u32 (0 = pruned land/seafloor)
 *   12..16 flags u32 (bits 0..3 = codec, 8..15 = wetRatio8, 16..23 = meanSpeed8, 24..31 = maxSpeed8)
 */

import { encodeTileKey, GMOC_TILE_APRON, GMOC_TILE_SIZE } from "./morton.js";

export const GMOCPACK_MAGIC = "GMOCPK01";
export const GMOCPACK_VERSION = 1;
export const GMOCPACK_HEADER_BYTES = 64;
export const GMOCPACK_ENTRY_BYTES = 16;

export const GMOCPACK_CODEC_RAW = 0;
export const GMOCPACK_CODEC_DEFLATE_RAW = 1;
export const GMOCPACK_CODEC_PAETH_DEFLATE_RAW = 2;

export const GMOCPACK_FLAG_PAETH = 1 << 0;
export const GMOCPACK_FLAG_DEFLATE_RAW = 1 << 1;

export interface GmocPackHeader {
  readonly version: number;
  readonly flags: number;
  readonly tileSize: number;
  readonly apron: number;
  readonly maxZoom: number;
  readonly timestepCount: number;
  readonly depthMeters: number;
  readonly vMax: number;
  readonly tMin: number;
  readonly tMax: number;
  readonly sMin: number;
  readonly sMax: number;
  readonly dirOffset: number;
  readonly dirLength: number;
  readonly entryCount: number;
  /** Byte offset in the archive where tile payload blobs begin (`dirOffset + dirLength`). */
  readonly payloadOffset: number;
}

export interface GmocPackEntry {
  readonly tileKey: number;
  /** Relative to `header.payloadOffset`. */
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly flags: number;
  readonly codec: number;
  readonly wetRatio: number;
  readonly meanSpeedNorm: number;
  readonly maxSpeedNorm: number;
}

export interface GmocPackDirectory {
  readonly header: GmocPackHeader;
  /** Compact typed columns for O(log N) binary search with zero GC overhead. */
  readonly tileKeys: Uint32Array;
  readonly byteOffsets: Uint32Array;
  readonly byteLengths: Uint32Array;
  readonly entryFlags: Uint32Array;
}

export interface RangeRequestItem {
  readonly tileKey: number;
  /** Absolute byte offset in the `.gmocpack` file (inclusive). */
  readonly start: number;
  /** Absolute byte end in the `.gmocpack` file (exclusive). */
  readonly end: number;
  readonly codec: number;
}

export interface CoalescedRangeBatch {
  /** Absolute start byte (inclusive, for HTTP `Range: bytes=start-(end-1)`). */
  readonly start: number;
  /** Absolute end byte (exclusive). */
  readonly end: number;
  readonly byteLength: number;
  readonly items: readonly RangeRequestItem[];
}

export interface CoalesceOptions {
  /** Merge two adjacent ranges if gap between them is strictly less than this (default 4096 B). */
  readonly maxGapBytes?: number;
  /** Maximum total bytes per merged HTTP Range request (default 131072 B = 128 KiB). */
  readonly maxBatchBytes?: number;
}

export function packEntryFlags(
  codec: number,
  wetRatio: number,
  meanSpeedNorm = 0,
  maxSpeedNorm = 0,
): number {
  const wet8 = Math.max(0, Math.min(255, Math.round(wetRatio * 255)));
  const mean8 = Math.max(0, Math.min(255, Math.round(meanSpeedNorm * 255)));
  const max8 = Math.max(0, Math.min(255, Math.round(maxSpeedNorm * 255)));
  return ((codec & 0xf) | (wet8 << 8) | (mean8 << 16) | (max8 << 24)) >>> 0;
}

/** Serialize a 64-byte `.gmocpack` v1 fixed header. */
export function writePackHeader(header: Omit<GmocPackHeader, "payloadOffset">): Uint8Array {
  const buf = new Uint8Array(GMOCPACK_HEADER_BYTES);
  for (let i = 0; i < 8; i++) buf[i] = GMOCPACK_MAGIC.charCodeAt(i);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  view.setUint16(8, header.version, true);
  view.setUint16(10, header.flags, true);
  view.setUint16(12, header.tileSize, true);
  view.setUint16(14, header.apron, true);
  view.setUint8(16, header.maxZoom);
  view.setUint8(17, 0);
  view.setUint16(18, header.timestepCount, true);
  view.setFloat32(20, header.depthMeters, true);
  view.setFloat32(24, header.vMax, true);
  view.setFloat32(28, header.tMin, true);
  view.setFloat32(32, header.tMax, true);
  view.setFloat32(36, header.sMin, true);
  view.setFloat32(40, header.sMax, true);
  view.setBigUint64(44, BigInt(header.dirOffset), true);
  view.setUint32(52, header.dirLength >>> 0, true);
  view.setUint32(56, header.entryCount >>> 0, true);
  view.setUint32(60, 0, true);
  return buf;
}

/** Parse and validate the 64-byte `.gmocpack` v1 fixed header. */
export function parsePackHeader(bytes: Uint8Array): GmocPackHeader {
  if (bytes.byteLength < GMOCPACK_HEADER_BYTES) {
    throw new Error(`Invalid .gmocpack header: expected at least ${GMOCPACK_HEADER_BYTES} bytes, got ${bytes.byteLength}.`);
  }
  let magic = "";
  for (let i = 0; i < 8; i++) magic += String.fromCharCode(bytes[i]!);
  if (magic !== GMOCPACK_MAGIC) {
    throw new Error(`Invalid .gmocpack magic: "${magic}" (expected "${GMOCPACK_MAGIC}").`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint16(8, true);
  if (version !== GMOCPACK_VERSION) {
    throw new Error(`Unsupported .gmocpack version: ${version}.`);
  }
  const flags = view.getUint16(10, true);
  const tileSize = view.getUint16(12, true);
  const apron = view.getUint16(14, true);
  const maxZoom = view.getUint8(16);
  const timestepCount = view.getUint16(18, true);
  const depthMeters = view.getFloat32(20, true);
  const vMax = view.getFloat32(24, true);
  const tMin = view.getFloat32(28, true);
  const tMax = view.getFloat32(32, true);
  const sMin = view.getFloat32(36, true);
  const sMax = view.getFloat32(40, true);
  const dirOffsetBig = view.getBigUint64(44, true);
  if (dirOffsetBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error("Invalid .gmocpack dirOffset exceeds safe integer range.");
  }
  const dirOffset = Number(dirOffsetBig);
  const dirLength = view.getUint32(52, true);
  const entryCount = view.getUint32(56, true);
  if (dirLength !== entryCount * GMOCPACK_ENTRY_BYTES) {
    throw new Error(`Corrupt .gmocpack directory size: dirLength=${dirLength}, entryCount=${entryCount}.`);
  }
  if (tileSize < 8 || apron * 2 >= tileSize) {
    throw new Error(`Invalid .gmocpack tile geometry: tileSize=${tileSize}, apron=${apron}.`);
  }
  if (!(vMax > 0) || !Number.isFinite(vMax)) {
    throw new Error(`Invalid .gmocpack vMax: ${vMax}.`);
  }
  return {
    version,
    flags,
    tileSize,
    apron,
    maxZoom,
    timestepCount,
    depthMeters,
    vMax,
    tMin,
    tMax,
    sMin,
    sMax,
    dirOffset,
    dirLength,
    entryCount,
    payloadOffset: dirOffset + dirLength,
  };
}

/** Parse the sorted 16-byte directory table buffer into compact typed columns. */
export function parsePackDirectory(header: GmocPackHeader, dirBytes: Uint8Array): GmocPackDirectory {
  if (dirBytes.byteLength < header.dirLength) {
    throw new Error(`Truncated .gmocpack directory: expected ${header.dirLength} bytes, got ${dirBytes.byteLength}.`);
  }
  const count = header.entryCount;
  const tileKeys = new Uint32Array(count);
  const byteOffsets = new Uint32Array(count);
  const byteLengths = new Uint32Array(count);
  const entryFlags = new Uint32Array(count);
  const view = new DataView(dirBytes.buffer, dirBytes.byteOffset, header.dirLength);
  let prevKey = -1;
  for (let i = 0; i < count; i++) {
    const off = i * GMOCPACK_ENTRY_BYTES;
    const key = view.getUint32(off, true);
    if (key <= prevKey) {
      throw new Error(`Unsorted or duplicate tileKey ${key} at directory index ${i}.`);
    }
    prevKey = key;
    tileKeys[i] = key;
    byteOffsets[i] = view.getUint32(off + 4, true);
    byteLengths[i] = view.getUint32(off + 8, true);
    entryFlags[i] = view.getUint32(off + 12, true);
  }
  return { header, tileKeys, byteOffsets, byteLengths, entryFlags };
}

/** O(log N) binary search for a tileKey in a parsed directory. Returns null if absent/pruned. */
export function lookupTileByKey(dir: GmocPackDirectory, tileKey: number): GmocPackEntry | null {
  const keys = dir.tileKeys;
  const target = tileKey >>> 0;
  let lo = 0;
  let hi = keys.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const k = keys[mid]!;
    if (k === target) {
      const byteLength = dir.byteLengths[mid]!;
      if (byteLength === 0) return null;
      const flags = dir.entryFlags[mid]!;
      return {
        tileKey: k,
        byteOffset: dir.byteOffsets[mid]!,
        byteLength,
        flags,
        codec: flags & 0xf,
        wetRatio: ((flags >>> 8) & 0xff) / 255,
        meanSpeedNorm: ((flags >>> 16) & 0xff) / 255,
        maxSpeedNorm: ((flags >>> 24) & 0xff) / 255,
      };
    }
    if (k < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return null;
}

/** Convenience lookup by (t, z, x, y). Returns null for land/seafloor-pruned tiles. */
export function lookupTile(
  dir: GmocPackDirectory,
  t: number,
  z: number,
  x: number,
  y: number,
): GmocPackEntry | null {
  return lookupTileByKey(dir, encodeTileKey(t, z, x, y));
}

/**
 * Coalesce a set of requested tile byte ranges into minimal HTTP Range requests.
 * Adjacent items separated by `< maxGapBytes` (default 4 KB) are merged into a single
 * Range batch up to `maxBatchBytes` (default 128 KB).
 */
export function coalesceRangeRequests(
  items: readonly RangeRequestItem[],
  options: CoalesceOptions = {},
): CoalescedRangeBatch[] {
  if (items.length === 0) return [];
  const maxGapBytes = options.maxGapBytes ?? 4096;
  const maxBatchBytes = options.maxBatchBytes ?? 131072;

  const sorted = [...items].sort((a, b) => a.start - b.start || a.end - b.end);
  const batches: CoalescedRangeBatch[] = [];

  let batchStart = sorted[0]!.start;
  let batchEnd = sorted[0]!.end;
  let batchItems: RangeRequestItem[] = [sorted[0]!];

  for (let i = 1; i < sorted.length; i++) {
    const item = sorted[i]!;
    const gap = item.start - batchEnd;
    const mergedEnd = Math.max(batchEnd, item.end);
    const mergedLen = mergedEnd - batchStart;
    if (gap < maxGapBytes && mergedLen <= maxBatchBytes) {
      batchEnd = mergedEnd;
      batchItems.push(item);
    } else {
      batches.push({
        start: batchStart,
        end: batchEnd,
        byteLength: batchEnd - batchStart,
        items: batchItems,
      });
      batchStart = item.start;
      batchEnd = item.end;
      batchItems = [item];
    }
  }
  batches.push({
    start: batchStart,
    end: batchEnd,
    byteLength: batchEnd - batchStart,
    items: batchItems,
  });

  return batches;
}

/** Assemble a complete `.gmocpack` v1 binary buffer in memory (used by fixture generator & tests). */
export interface PackTileRecordInput {
  readonly t: number;
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly payload: Uint8Array;
  readonly codec: number;
  readonly wetRatio: number;
  readonly meanSpeedNorm?: number;
  readonly maxSpeedNorm?: number;
}

export interface PackBuildInput {
  readonly depthMeters: number;
  readonly maxZoom: number;
  readonly timestepCount: number;
  readonly vMax: number;
  readonly tMin: number;
  readonly tMax: number;
  readonly sMin: number;
  readonly sMax: number;
  readonly tileSize?: number;
  readonly apron?: number;
  readonly flags?: number;
  /** Wet tiles only; pruned land tiles are omitted automatically. */
  readonly tiles: readonly PackTileRecordInput[];
}

export function buildPackBinary(input: PackBuildInput): Uint8Array {
  const tileSize = input.tileSize ?? GMOC_TILE_SIZE;
  const apron = input.apron ?? GMOC_TILE_APRON;
  const flags = input.flags ?? (GMOCPACK_FLAG_PAETH | GMOCPACK_FLAG_DEFLATE_RAW);

  // Filter out any empty/pruned tiles and lay out payloads in (z, t, morton2D(x, y)) order.
  const wetTiles = input.tiles.filter(tile => tile.payload.byteLength > 0);
  const payloadOrdered = [...wetTiles].sort((a, b) => {
    if (a.z !== b.z) return a.z - b.z;
    if (a.t !== b.t) return a.t - b.t;
    return (encodeTileKey(0, 0, a.x, a.y) & 0xffff) - (encodeTileKey(0, 0, b.x, b.y) & 0xffff);
  });

  let totalPayloadBytes = 0;
  const placed = payloadOrdered.map(tile => {
    const byteOffset = totalPayloadBytes;
    const byteLength = tile.payload.byteLength;
    totalPayloadBytes += byteLength;
    return {
      tileKey: encodeTileKey(tile.t, tile.z, tile.x, tile.y),
      byteOffset,
      byteLength,
      flags: packEntryFlags(
        tile.codec,
        tile.wetRatio,
        tile.meanSpeedNorm ?? 0,
        tile.maxSpeedNorm ?? 0,
      ),
      payload: tile.payload,
    };
  });

  // Sort directory entries ascending by tileKey for O(log N) binary search.
  const dirOrdered = [...placed].sort((a, b) => a.tileKey - b.tileKey);
  const dirOffset = GMOCPACK_HEADER_BYTES;
  const dirLength = dirOrdered.length * GMOCPACK_ENTRY_BYTES;
  const payloadOffset = dirOffset + dirLength;
  const totalBytes = payloadOffset + totalPayloadBytes;

  const out = new Uint8Array(totalBytes);
  const headerBytes = writePackHeader({
    version: GMOCPACK_VERSION,
    flags,
    tileSize,
    apron,
    maxZoom: input.maxZoom,
    timestepCount: input.timestepCount,
    depthMeters: input.depthMeters,
    vMax: input.vMax,
    tMin: input.tMin,
    tMax: input.tMax,
    sMin: input.sMin,
    sMax: input.sMax,
    dirOffset,
    dirLength,
    entryCount: dirOrdered.length,
  });
  out.set(headerBytes, 0);

  const dirView = new DataView(out.buffer, out.byteOffset + dirOffset, dirLength);
  for (let i = 0; i < dirOrdered.length; i++) {
    const entry = dirOrdered[i]!;
    const off = i * GMOCPACK_ENTRY_BYTES;
    dirView.setUint32(off, entry.tileKey, true);
    dirView.setUint32(off + 4, entry.byteOffset, true);
    dirView.setUint32(off + 8, entry.byteLength, true);
    dirView.setUint32(off + 12, entry.flags, true);
  }

  for (const item of placed) {
    out.set(item.payload, payloadOffset + item.byteOffset);
  }

  return out;
}
