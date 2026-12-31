import { deflateRawSync, inflateRawSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import {
  GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
  GMOC_TILE_SIZE,
  buildPackBinary,
  lookupTile,
  paethDecodePlanar,
  paethEncodePlanar,
  parsePackDirectory,
  parsePackHeader,
  readQuantizedTexel,
  tilesXForZoom,
  tilesYForZoom,
  validateGmocManifest,
} from "../src/index.js";
import {
  DEFAULT_DEPTH_SPECS,
  generateSyntheticTile,
  sampleSyntheticOcean,
} from "../src/fixtures/syntheticOcean.js";

describe("Synthetic AMOC ocean fixture & end-to-end pack integrity", () => {
  it("models northward warm Gulf Stream (5 m) over southward cold NADW (1500 m)", () => {
    // Off Cape Hatteras / Western North Atlantic
    const shallow = sampleSyntheticOcean(-70.0, 36.5, 5, 0, 12);
    const deep = sampleSyntheticOcean(-66.0, 38.0, 1500, 0, 12);

    expect(shallow.isWet).toBe(true);
    expect(deep.isWet).toBe(true);
    // Surface Gulf Stream flows briskly northeastward (> 1 m/s) and is warm
    expect(shallow.u).toBeGreaterThan(0.8);
    expect(shallow.v).toBeGreaterThan(0.4);
    expect(shallow.tempC).toBeGreaterThan(15);
    // Deep NADW flows southward beneath the Gulf Stream and is cold
    expect(deep.v).toBeLessThan(-0.1);
    expect(deep.tempC).toBeLessThan(6);
  });

  it("prunes continental land tiles and >60% of abyssal 4000 m tiles at LOD 3", () => {
    const surfaceSpec = DEFAULT_DEPTH_SPECS[0]!;
    const abyssalSpec = DEFAULT_DEPTH_SPECS[DEFAULT_DEPTH_SPECS.length - 1]!;
    const tx = tilesXForZoom(3);
    const ty = tilesYForZoom(3);
    let surfaceDry = 0;
    let abyssalDry = 0;
    const total = tx * ty;

    for (let y = 0; y < ty; y++) {
      for (let x = 0; x < tx; x++) {
        if (generateSyntheticTile(3, x, y, surfaceSpec.depthMeters, 0, surfaceSpec).wetCount === 0) {
          surfaceDry++;
        }
        if (generateSyntheticTile(3, x, y, abyssalSpec.depthMeters, 0, abyssalSpec).wetCount === 0) {
          abyssalDry++;
        }
      }
    }

    expect(surfaceDry).toBeGreaterThan(10);
    expect(abyssalDry).toBeGreaterThan(surfaceDry);
    expect(abyssalDry / total).toBeGreaterThan(0.6);
  });

  it("round-trips compressed Paeth+deflate-raw synthetic tiles inside a .gmocpack", () => {
    const spec = DEFAULT_DEPTH_SPECS[0]!;
    const rawTile = generateSyntheticTile(0, 0, 0, spec.depthMeters, 0, spec);
    const compressed = deflateRawSync(paethEncodePlanar(rawTile.rgba, GMOC_TILE_SIZE), { level: 9 });
    // Verify compressed tile stays compact (< 10 KB)
    expect(compressed.byteLength).toBeLessThan(10_240);

    const pack = buildPackBinary({
      depthMeters: spec.depthMeters,
      maxZoom: 0,
      timestepCount: 1,
      vMax: spec.vMax,
      tMin: spec.tMin,
      tMax: spec.tMax,
      sMin: spec.sMin,
      sMax: spec.sMax,
      tiles: [
        {
          t: 0,
          z: 0,
          x: 0,
          y: 0,
          payload: new Uint8Array(compressed.buffer, compressed.byteOffset, compressed.byteLength),
          codec: GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
          wetRatio: rawTile.wetRatio,
          meanSpeedNorm: rawTile.meanSpeedNorm,
          maxSpeedNorm: rawTile.maxSpeedNorm,
        },
      ],
    });

    const header = parsePackHeader(pack);
    const dir = parsePackDirectory(header, pack.subarray(header.dirOffset, header.dirOffset + header.dirLength));
    const entry = lookupTile(dir, 0, 0, 0, 0)!;
    const slice = pack.subarray(header.payloadOffset + entry.byteOffset, header.payloadOffset + entry.byteOffset + entry.byteLength);
    const inflated = inflateRawSync(slice);
    const decoded = paethDecodePlanar(new Uint8Array(inflated.buffer, inflated.byteOffset, inflated.byteLength), GMOC_TILE_SIZE);

    expect(Buffer.compare(Buffer.from(decoded), Buffer.from(rawTile.rgba))).toBe(0);
    // Spot check a wet texel decodes back cleanly
    let checkedWet = false;
    for (let i = 0; i < decoded.byteLength; i += 4) {
      if (decoded[i + 3]! > 0) {
        const s = readQuantizedTexel(decoded, i, spec);
        expect(s.isWet).toBe(true);
        expect(Number.isFinite(s.u)).toBe(true);
        expect(Number.isFinite(s.tempC)).toBe(true);
        checkedWet = true;
        break;
      }
    }
    expect(checkedWet).toBe(true);
  });

  it("validates manifest v1 schema and rejects invalid versions", () => {
    const valid = validateGmocManifest({
      schemaVersion: 1,
      datasetId: "test",
      title: "Test Ocean",
      maxZoom: 3,
      timestamps: ["2023-01-15"],
      depths: [
        {
          depthMeters: 5,
          packUrl: "./depth-0005m.gmocpack",
          vMax: 2.5,
          tRange: { min: -2, max: 32 },
          sRange: { min: 30, max: 38 },
        },
      ],
    });
    expect(valid.depths[0]!.depthMeters).toBe(5);
    expect(() => validateGmocManifest({ schemaVersion: 2 })).toThrow();
  });
});
