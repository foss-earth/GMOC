#!/usr/bin/env node
/**
 * Offline multi-LOD `.gmocpack` v1 fixture generator driven by `syntheticOcean.ts`.
 * Generates valid, Range-streamable `.gmocpack` files + `manifest.json` with zero
 * network dependencies for local dev, unit tests, and CI verification.
 *
 * Usage:
 *   node pipeline/generate_fixture_pack.mjs [--out public/data] [--max-zoom 3] [--timesteps 12]
 */
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { deflateRawSync } from "node:zlib";

import {
  GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
  GMOCPACK_FLAG_DEFLATE_RAW,
  GMOCPACK_FLAG_PAETH,
  GMOC_TILE_APRON,
  GMOC_TILE_SIZE,
  buildPackBinary,
  paethEncodePlanar,
  tilesXForZoom,
  tilesYForZoom,
} from "../dist/index.js";
import {
  DEFAULT_DEPTH_SPECS,
  DEFAULT_MONTHLY_TIMESTAMPS,
  generateSyntheticTile,
} from "../dist/fixtures/syntheticOcean.js";

const ROOT = path.resolve(fileURLToPath(new URL("..", import.meta.url)));

function parseArgs(argv) {
  let outDir = path.join(ROOT, "public", "data");
  let maxZoom = 3;
  let timesteps = 12;
  let depthsFilter = null;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--out" && argv[i + 1]) {
      outDir = path.resolve(ROOT, argv[++i]);
    } else if (arg === "--max-zoom" && argv[i + 1]) {
      maxZoom = Number(argv[++i]);
    } else if (arg === "--timesteps" && argv[i + 1]) {
      timesteps = Number(argv[++i]);
    } else if (arg === "--depths" && argv[i + 1]) {
      depthsFilter = new Set(argv[++i].split(",").map(Number));
    }
  }
  if (!Number.isInteger(maxZoom) || maxZoom < 0 || maxZoom > 4) {
    throw new Error(`Invalid --max-zoom ${maxZoom} (must be integer 0..4).`);
  }
  if (!Number.isInteger(timesteps) || timesteps < 1 || timesteps > 24) {
    throw new Error(`Invalid --timesteps ${timesteps} (must be integer 1..24).`);
  }
  return { outDir, maxZoom, timesteps, depthsFilter };
}

function padDepth(depthMeters) {
  return String(Math.round(depthMeters)).padStart(4, "0");
}

function buildTimestamps(count) {
  if (count <= DEFAULT_MONTHLY_TIMESTAMPS.length) {
    return DEFAULT_MONTHLY_TIMESTAMPS.slice(0, count);
  }
  const out = [];
  const baseMs = Date.UTC(2023, 0, 1);
  const stepMs = (365 * 86400 * 1000) / count;
  for (let i = 0; i < count; i++) {
    out.push(new Date(baseMs + Math.round(i * stepMs)).toISOString().slice(0, 10));
  }
  return out;
}

function main() {
  const { outDir, maxZoom, timesteps, depthsFilter } = parseArgs(process.argv.slice(2));
  mkdirSync(outDir, { recursive: true });

  const specs = depthsFilter
    ? DEFAULT_DEPTH_SPECS.filter(s => depthsFilter.has(s.depthMeters))
    : DEFAULT_DEPTH_SPECS;

  const timestamps = buildTimestamps(timesteps);
  const manifestDepths = [];
  let grandTotalBytes = 0;

  const startedAt = performance.now();
  for (const spec of specs) {
    const tiles = [];
    let totalSlots = 0;
    let wetSlots = 0;

    for (let z = 0; z <= maxZoom; z++) {
      const tx = tilesXForZoom(z);
      const ty = tilesYForZoom(z);
      for (let t = 0; t < timesteps; t++) {
        for (let y = 0; y < ty; y++) {
          for (let x = 0; x < tx; x++) {
            totalSlots++;
            const generated = generateSyntheticTile(
              z,
              x,
              y,
              spec.depthMeters,
              t,
              spec,
              timesteps,
              GMOC_TILE_SIZE,
              GMOC_TILE_APRON,
            );
            // Land & bathymetry pruning: omit tiles with 0 wet cells.
            if (generated.wetCount === 0) continue;
            wetSlots++;
            const planar = paethEncodePlanar(generated.rgba, GMOC_TILE_SIZE);
            const compressed = deflateRawSync(planar, { level: 9 });
            tiles.push({
              t,
              z,
              x,
              y,
              payload: new Uint8Array(compressed.buffer, compressed.byteOffset, compressed.byteLength),
              codec: GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
              wetRatio: generated.wetRatio,
              meanSpeedNorm: generated.meanSpeedNorm,
              maxSpeedNorm: generated.maxSpeedNorm,
            });
          }
        }
      }
    }

    const packBytes = buildPackBinary({
      depthMeters: spec.depthMeters,
      maxZoom,
      timestepCount: timesteps,
      vMax: spec.vMax,
      tMin: spec.tMin,
      tMax: spec.tMax,
      sMin: spec.sMin,
      sMax: spec.sMax,
      tileSize: GMOC_TILE_SIZE,
      apron: GMOC_TILE_APRON,
      flags: GMOCPACK_FLAG_PAETH | GMOCPACK_FLAG_DEFLATE_RAW,
      tiles,
    });

    const filename = `depth-${padDepth(spec.depthMeters)}m.gmocpack`;
    const filePath = path.join(outDir, filename);
    writeFileSync(filePath, packBytes);
    const sha256 = createHash("sha256").update(packBytes).digest("hex");
    grandTotalBytes += packBytes.byteLength;

    const prunedPct = totalSlots > 0 ? (((totalSlots - wetSlots) / totalSlots) * 100).toFixed(1) : "0.0";
    console.log(
      `[gmoc-fixture] ${filename}: ${(packBytes.byteLength / 1024).toFixed(1)} KB ` +
      `(${wetSlots}/${totalSlots} wet tiles, ${prunedPct}% pruned)`,
    );

    manifestDepths.push({
      depthMeters: spec.depthMeters,
      label: spec.label,
      packUrl: `./${filename}`,
      vMax: spec.vMax,
      tRange: { min: spec.tMin, max: spec.tMax },
      sRange: { min: spec.sMin, max: spec.sMax },
      maxZoom,
      byteLength: packBytes.byteLength,
      wetTileCount: wetSlots,
      totalTileCount: totalSlots,
      sha256,
    });
  }

  const manifest = {
    schemaVersion: 1,
    datasetId: `synthetic-gmoc-v1-z${maxZoom}-t${timesteps}`,
    title: "Synthetic GMOC / AMOC Dev Fixture (ECCO2-Compatible)",
    source: "Analytical Global Gyre + AMOC Fixture (swap with NASA ECCO2/V4r4 via pipeline/build_ecco_gmoc.py)",
    attribution: "Ocean velocity, temperature & salinity derived from NASA ECCO / ECCO2 (MITgcm) schema; dev fixture generated analytically.",
    generatedAt: new Date().toISOString(),
    tileSize: GMOC_TILE_SIZE,
    apron: GMOC_TILE_APRON,
    maxZoom,
    timestamps,
    periodicLoop: true,
    depths: manifestDepths,
  };

  const manifestPath = path.join(outDir, "manifest.json");
  writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  const elapsedSec = ((performance.now() - startedAt) / 1000).toFixed(2);
  console.log(
    `[gmoc-fixture] Wrote ${manifestPath} + ${manifestDepths.length} packs ` +
    `(${(grandTotalBytes / (1024 * 1024)).toFixed(2)} MB total) in ${elapsedSec}s.`,
  );
}

main();
