import { describe, expect, it } from "vitest";
import {
  GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
  GMOCPACK_HEADER_BYTES,
  buildPackBinary,
  coalesceRangeRequests,
  encodeTileKey,
  lookupTile,
  parsePackDirectory,
  parsePackHeader,
} from "../src/index.js";

describe(".gmocpack v1 binary reader/writer", () => {
  it("writes and parses 64-byte header, sorted directory, Morton payload layout, and omits pruned land tiles", () => {
    const payloadA = new Uint8Array([1, 2, 3, 4, 5]);
    const payloadB = new Uint8Array([9, 8, 7, 6]);
    const payloadC = new Uint8Array([42, 43, 44, 45, 46, 47]);

    const pack = buildPackBinary({
      depthMeters: 1500,
      maxZoom: 2,
      timestepCount: 12,
      vMax: 0.65,
      tMin: -0.5,
      tMax: 8.5,
      sMin: 34.2,
      sMax: 35.5,
      tiles: [
        // Deliberately unsorted input order + one empty (pruned) tile
        { t: 1, z: 2, x: 3, y: 1, payload: payloadC, codec: GMOCPACK_CODEC_PAETH_DEFLATE_RAW, wetRatio: 0.8 },
        { t: 0, z: 0, x: 1, y: 0, payload: payloadB, codec: GMOCPACK_CODEC_PAETH_DEFLATE_RAW, wetRatio: 0.9 },
        { t: 0, z: 0, x: 0, y: 0, payload: payloadA, codec: GMOCPACK_CODEC_PAETH_DEFLATE_RAW, wetRatio: 1.0 },
        { t: 0, z: 2, x: 0, y: 0, payload: new Uint8Array(0), codec: GMOCPACK_CODEC_PAETH_DEFLATE_RAW, wetRatio: 0 },
      ],
    });

    const header = parsePackHeader(pack.subarray(0, GMOCPACK_HEADER_BYTES));
    expect(header.version).toBe(1);
    expect(header.tileSize).toBe(64);
    expect(header.apron).toBe(1);
    expect(header.depthMeters).toBeCloseTo(1500, 3);
    expect(header.vMax).toBeCloseTo(0.65, 5);
    expect(header.entryCount).toBe(3); // empty land tile pruned!

    const dir = parsePackDirectory(
      header,
      pack.subarray(header.dirOffset, header.dirOffset + header.dirLength),
    );

    const e0 = lookupTile(dir, 0, 0, 0, 0);
    const e1 = lookupTile(dir, 0, 0, 1, 0);
    const e2 = lookupTile(dir, 1, 2, 3, 1);
    const pruned = lookupTile(dir, 0, 2, 0, 0);

    expect(pruned).toBeNull();
    expect(e0).not.toBeNull();
    expect(e1).not.toBeNull();
    expect(e2).not.toBeNull();

    // Verify LOD 0 payloads precede LOD 2 payloads in (z, t, morton2D) order
    expect(e0!.byteOffset).toBe(0);
    expect(e1!.byteOffset).toBe(payloadA.byteLength);
    expect(e2!.byteOffset).toBe(payloadA.byteLength + payloadB.byteLength);

    // Extract payload slices by offset and check exact byte equality
    expect(
      pack.subarray(header.payloadOffset + e2!.byteOffset, header.payloadOffset + e2!.byteOffset + e2!.byteLength),
    ).toEqual(payloadC);
  });

  it("coalesces adjacent Range requests separated by < 4 KB gaps up to 128 KB batches", () => {
    const batches = coalesceRangeRequests([
      { tileKey: encodeTileKey(0, 2, 1, 1), start: 10_000, end: 14_000, codec: 2 },
      { tileKey: encodeTileKey(0, 2, 2, 1), start: 16_000, end: 21_000, codec: 2 }, // gap = 2000 < 4096 -> merge
      { tileKey: encodeTileKey(0, 2, 3, 1), start: 30_000, end: 35_000, codec: 2 }, // gap = 9000 >= 4096 -> split
      { tileKey: encodeTileKey(0, 2, 4, 1), start: 36_000, end: 170_000, codec: 2 }, // merged len > 128 KB -> split
    ]);

    expect(batches).toHaveLength(3);
    expect(batches[0]!.start).toBe(10_000);
    expect(batches[0]!.end).toBe(21_000);
    expect(batches[0]!.items).toHaveLength(2);
    expect(batches[1]!.start).toBe(30_000);
    expect(batches[1]!.end).toBe(35_000);
    expect(batches[2]!.start).toBe(36_000);
    expect(batches[2]!.end).toBe(170_000);
  });
});
