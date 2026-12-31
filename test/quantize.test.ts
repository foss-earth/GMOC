import { describe, expect, it } from "vitest";
import {
  GMOC_TILE_SIZE,
  apronSlotUV,
  decodeMorton2D,
  decodeSalinity,
  decodeTemperature,
  decodeTileKey,
  decodeVelocity,
  encodeSalinityWet,
  encodeTemperature,
  encodeTileKey,
  encodeVelocity,
  morton2D,
  paethDecodePlanar,
  paethEncodePlanar,
  sampleTileBilinear,
} from "../src/index.js";
import { DEFAULT_DEPTH_SPECS, generateSyntheticTile } from "../src/fixtures/syntheticOcean.js";

describe("Morton Z-order & tileKey encoding", () => {
  it("round-trips 2D Morton coordinates across z = 0..4", () => {
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 32; x++) {
        const code = morton2D(x, y);
        expect(decodeMorton2D(code)).toEqual([x, y]);
      }
    }
  });

  it("packs and unpacks (t, z, x, y) into 32-bit unsigned tileKey", () => {
    const key = encodeTileKey(23, 4, 31, 15);
    expect(key).toBeGreaterThanOrEqual(0);
    expect(decodeTileKey(key)).toEqual({ t: 23, z: 4, x: 31, y: 15 });
  });
});

describe("Signed-square-root velocity & scalar quantization", () => {
  it("encodes exact 0.0 velocity to 128 and decodes back to 0.0", () => {
    expect(encodeVelocity(0, 2.5)).toBe(128);
    expect(decodeVelocity(128, 2.5)).toBe(0);
  });

  it("keeps deep AMOC velocity round-trip error strictly < 0.002 m/s", () => {
    const deepVMax = 0.42; // 1500 m NADW slab
    for (let v = -0.15; v <= 0.15; v += 0.005) {
      const q = encodeVelocity(v, deepVMax);
      expect(q).toBeGreaterThanOrEqual(1);
      expect(q).toBeLessThanOrEqual(255);
      const decoded = decodeVelocity(q, deepVMax);
      expect(Math.abs(decoded - v)).toBeLessThan(0.002);
    }
    // Even on surface slab (vMax = 2.5 m/s), slow 0.02..0.15 m/s flows retain high accuracy
    for (const v of [-0.15, -0.05, -0.02, 0.02, 0.05, 0.15]) {
      const decoded = decodeVelocity(encodeVelocity(v, 2.5), 2.5);
      expect(Math.abs(decoded - v)).toBeLessThan(0.004);
    }
  });

  it("reserves alpha === 0 strictly for land and maps wet salinity into [1..255]", () => {
    expect(encodeSalinityWet(30.0, 30.0, 38.0)).toBe(1);
    expect(encodeSalinityWet(38.0, 30.0, 38.0)).toBe(255);
    expect(Number.isNaN(decodeSalinity(0, 30.0, 38.0))).toBe(true);
    expect(decodeSalinity(1, 30.0, 38.0)).toBeCloseTo(30.0, 5);
    expect(decodeSalinity(255, 30.0, 38.0)).toBeCloseTo(38.0, 5);
    expect(decodeTemperature(encodeTemperature(15.0, -2.0, 32.0), -2.0, 32.0)).toBeCloseTo(15.0, 0);
  });

  it("round-trips planar Paeth residual filter bit-for-bit", () => {
    const spec = DEFAULT_DEPTH_SPECS[0]!;
    const tile = generateSyntheticTile(1, 1, 0, spec.depthMeters, 0, spec);
    const planar = paethEncodePlanar(tile.rgba, GMOC_TILE_SIZE);
    const restored = paethDecodePlanar(planar, GMOC_TILE_SIZE);
    expect(Buffer.compare(Buffer.from(restored), Buffer.from(tile.rgba))).toBe(0);
  });
});

describe("Aproned tile zero-seam boundary continuity", () => {
  it("maps apronSlotUV [0, 1] -> [1/64, 63/64]", () => {
    expect(apronSlotUV(0, 0)).toEqual([1 / 64, 1 / 64]);
    expect(apronSlotUV(1, 1)).toEqual([63 / 64, 63 / 64]);
  });

  it("matches bilinear velocity/T/S identically across horizontal tile borders and +/-180 antimeridian", () => {
    const spec = DEFAULT_DEPTH_SPECS[0]!;
    // Adjacent tiles in Pacific at z = 2: x = 7 (east edge +180) and x = 0 (west edge -180)
    const westOfDateline = generateSyntheticTile(2, 7, 2, spec.depthMeters, 3, spec);
    const eastOfDateline = generateSyntheticTile(2, 0, 2, spec.depthMeters, 3, spec);

    for (const fy of [0.1, 0.35, 0.5, 0.72, 0.9]) {
      const sLeft = sampleTileBilinear(westOfDateline.rgba, 1.0, fy, spec);
      const sRight = sampleTileBilinear(eastOfDateline.rgba, 0.0, fy, spec);
      expect(sLeft.isWet).toBe(sRight.isWet);
      if (sLeft.isWet) {
        expect(sLeft.u).toBeCloseTo(sRight.u, 6);
        expect(sLeft.v).toBeCloseTo(sRight.v, 6);
        expect(sLeft.tempC).toBeCloseTo(sRight.tempC, 6);
        expect(sLeft.salinityPsu).toBeCloseTo(sRight.salinityPsu, 6);
      }
    }

    // Vertical boundary between y = 1 and y = 2 in Atlantic (z = 2, x = 3)
    const northTile = generateSyntheticTile(2, 3, 1, spec.depthMeters, 2, spec);
    const southTile = generateSyntheticTile(2, 3, 2, spec.depthMeters, 2, spec);
    for (const fx of [0.15, 0.45, 0.8]) {
      const sNorth = sampleTileBilinear(northTile.rgba, fx, 1.0, spec);
      const sSouth = sampleTileBilinear(southTile.rgba, fx, 0.0, spec);
      expect(sNorth.isWet).toBe(sSouth.isWet);
      if (sNorth.isWet) {
        expect(sNorth.u).toBeCloseTo(sSouth.u, 6);
        expect(sNorth.v).toBeCloseTo(sSouth.v, 6);
        expect(sNorth.tempC).toBeCloseTo(sSouth.tempC, 6);
        expect(sNorth.salinityPsu).toBeCloseTo(sSouth.salinityPsu, 6);
      }
    }
  });
});
