/**
 * Manifest v1 schema, validator, and core state/telemetry types for `@foss-earth/gmoc`.
 * Zero DOM, Node, or Babylon dependencies.
 */

import { GMOC_TILE_APRON, GMOC_TILE_SIZE } from "./morton.js";

export const GMOC_MANIFEST_VERSION = 1 as const;

/** Default curated 8 GMOC depth levels in meters (surface to abyssal AABW). */
export const DEFAULT_GMOC_DEPTHS_METERS = Object.freeze([
  5, 100, 300, 600, 1000, 1500, 2500, 4000,
] as const);

/** Default NASA SVS Perpetual Ocean 2 shallow/deep boundary in meters. */
export const GMOC_SHALLOW_DEEP_BOUNDARY_M = 600;

export type GmocDepthMode = "single" | "dual";
export type GmocColorBy = "depth" | "amoc" | "temperature" | "salinity" | "speed";
export type GmocDensityTier = "auto" | "low" | "medium" | "high";
export type GmocSpeedPreset = "slow" | "normal" | "fast";
export type GmocBackendKind = "webgpu" | "webgl2" | "webgl1";

export interface GmocRange2 {
  readonly min: number;
  readonly max: number;
}

export interface GmocDepthSlabManifest {
  readonly depthMeters: number;
  readonly label?: string;
  readonly packUrl: string;
  /** Optional loose-tile URL template fallback when HTTP Range requests are unavailable. */
  readonly tileUrlTemplate?: string;
  readonly vMax: number;
  readonly tRange: GmocRange2;
  readonly sRange: GmocRange2;
  readonly maxZoom: number;
  readonly byteLength?: number;
  readonly wetTileCount?: number;
  readonly totalTileCount?: number;
  readonly sha256?: string;
}

export interface GmocManifest {
  readonly schemaVersion: 1;
  readonly datasetId: string;
  readonly title: string;
  readonly source: string;
  readonly attribution: string;
  readonly generatedAt: string;
  readonly tileSize: number;
  readonly apron: number;
  readonly maxZoom: number;
  readonly timestamps: readonly string[];
  readonly periodicLoop: boolean;
  readonly depths: readonly GmocDepthSlabManifest[];
}

export interface GmocState {
  readonly enabled: boolean;
  readonly playing: boolean;
  readonly mode: GmocDepthMode;
  readonly depthMeters: number;
  readonly deepDepthMeters: number;
  readonly colorBy: GmocColorBy;
  readonly speed: GmocSpeedPreset;
  readonly density: GmocDensityTier;
  readonly trailLength: number;
  readonly scalarOverlay: boolean;
  readonly timeIndex: number;
  readonly dataUrl: string;
}

export interface GmocTelemetry {
  readonly backend: GmocBackendKind | "none";
  readonly activeParticles: number;
  readonly trailVertices: number;
  readonly residentTiles: number;
  readonly atlasCapacity: number;
  readonly inFlightRequests: number;
  readonly streamedBytes: number;
  readonly rangeRequests: number;
  readonly coalescedRequests: number;
  readonly currentZoomMax: number;
  readonly datasetTitle: string;
  readonly attribution: string;
  readonly lastError: string | null;
}

export function defaultGmocState(dataUrl = "./data/gmoc/manifest.json"): GmocState {
  return {
    enabled: false,
    playing: true,
    mode: "dual",
    depthMeters: 5,
    deepDepthMeters: 1500,
    colorBy: "depth",
    speed: "normal",
    density: "auto",
    trailLength: 1.0,
    scalarOverlay: false,
    timeIndex: 0,
    dataUrl,
  };
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function isNonEmptyString(v: unknown): v is string {
  return typeof v === "string" && v.trim().length > 0;
}

function validateRange(raw: unknown, label: string): GmocRange2 {
  if (!raw || typeof raw !== "object") {
    throw new Error(`Manifest ${label} must be an object with min and max.`);
  }
  const obj = raw as Record<string, unknown>;
  if (!isFiniteNumber(obj.min) || !isFiniteNumber(obj.max) || obj.max <= obj.min) {
    throw new Error(`Manifest ${label} must satisfy finite min < max.`);
  }
  return { min: obj.min, max: obj.max };
}

/** Validate and normalize an untrusted JSON payload into a typed `GmocManifest` v1. */
export function validateGmocManifest(raw: unknown): GmocManifest {
  if (!raw || typeof raw !== "object") {
    throw new Error("GMOC manifest must be a JSON object.");
  }
  const obj = raw as Record<string, unknown>;
  if (obj.schemaVersion !== GMOC_MANIFEST_VERSION) {
    throw new Error(`Unsupported GMOC manifest schemaVersion: ${String(obj.schemaVersion)}.`);
  }
  if (!isNonEmptyString(obj.datasetId)) throw new Error("GMOC manifest requires datasetId.");
  if (!isNonEmptyString(obj.title)) throw new Error("GMOC manifest requires title.");
  const tileSize = obj.tileSize === undefined ? GMOC_TILE_SIZE : obj.tileSize;
  const apron = obj.apron === undefined ? GMOC_TILE_APRON : obj.apron;
  if (!Number.isInteger(tileSize) || (tileSize as number) < 8 || (tileSize as number) > 256) {
    throw new Error(`Invalid GMOC tileSize: ${String(tileSize)}.`);
  }
  if (!Number.isInteger(apron) || (apron as number) < 0 || (apron as number) * 2 >= (tileSize as number)) {
    throw new Error(`Invalid GMOC apron: ${String(apron)}.`);
  }
  if (!Number.isInteger(obj.maxZoom) || (obj.maxZoom as number) < 0 || (obj.maxZoom as number) > 6) {
    throw new Error(`Invalid GMOC maxZoom: ${String(obj.maxZoom)}.`);
  }
  if (!Array.isArray(obj.timestamps) || obj.timestamps.length < 1 || !obj.timestamps.every(isNonEmptyString)) {
    throw new Error("GMOC manifest requires a non-empty timestamps string array.");
  }
  if (!Array.isArray(obj.depths) || obj.depths.length < 1) {
    throw new Error("GMOC manifest requires at least one depth slab.");
  }

  const depths: GmocDepthSlabManifest[] = obj.depths.map((entry, idx) => {
    if (!entry || typeof entry !== "object") {
      throw new Error(`GMOC manifest depths[${idx}] must be an object.`);
    }
    const d = entry as Record<string, unknown>;
    if (!isFiniteNumber(d.depthMeters) || d.depthMeters < 0) {
      throw new Error(`GMOC manifest depths[${idx}].depthMeters must be >= 0.`);
    }
    if (!isNonEmptyString(d.packUrl)) {
      throw new Error(`GMOC manifest depths[${idx}].packUrl must be a non-empty string.`);
    }
    if (!isFiniteNumber(d.vMax) || d.vMax <= 0) {
      throw new Error(`GMOC manifest depths[${idx}].vMax must be > 0.`);
    }
    const slabMaxZoom = d.maxZoom === undefined ? (obj.maxZoom as number) : d.maxZoom;
    if (!Number.isInteger(slabMaxZoom) || (slabMaxZoom as number) < 0 || (slabMaxZoom as number) > (obj.maxZoom as number)) {
      throw new Error(`GMOC manifest depths[${idx}].maxZoom is out of range.`);
    }
    return {
      depthMeters: d.depthMeters,
      ...(isNonEmptyString(d.label) ? { label: d.label } : {}),
      packUrl: d.packUrl,
      ...(isNonEmptyString(d.tileUrlTemplate) ? { tileUrlTemplate: d.tileUrlTemplate } : {}),
      vMax: d.vMax,
      tRange: validateRange(d.tRange, `depths[${idx}].tRange`),
      sRange: validateRange(d.sRange, `depths[${idx}].sRange`),
      maxZoom: slabMaxZoom as number,
      ...(isFiniteNumber(d.byteLength) ? { byteLength: d.byteLength } : {}),
      ...(isFiniteNumber(d.wetTileCount) ? { wetTileCount: d.wetTileCount } : {}),
      ...(isFiniteNumber(d.totalTileCount) ? { totalTileCount: d.totalTileCount } : {}),
      ...(isNonEmptyString(d.sha256) ? { sha256: d.sha256 } : {}),
    };
  });

  depths.sort((a, b) => a.depthMeters - b.depthMeters);

  return {
    schemaVersion: 1,
    datasetId: obj.datasetId.trim(),
    title: obj.title.trim(),
    source: isNonEmptyString(obj.source) ? obj.source.trim() : "NASA ECCO / ECCO2",
    attribution: isNonEmptyString(obj.attribution)
      ? obj.attribution.trim()
      : "Ocean velocity, temperature & salinity derived from NASA ECCO / ECCO2 (MITgcm).",
    generatedAt: isNonEmptyString(obj.generatedAt) ? obj.generatedAt.trim() : "",
    tileSize: tileSize as number,
    apron: apron as number,
    maxZoom: obj.maxZoom as number,
    timestamps: obj.timestamps.map(s => s.trim()),
    periodicLoop: obj.periodicLoop !== false,
    depths,
  };
}

/** Find the closest depth slab in a manifest for a requested depth in meters. */
export function resolveNearestDepthSlab(
  manifest: GmocManifest,
  depthMeters: number,
): GmocDepthSlabManifest {
  let best = manifest.depths[0]!;
  let bestDiff = Math.abs(best.depthMeters - depthMeters);
  for (let i = 1; i < manifest.depths.length; i++) {
    const candidate = manifest.depths[i]!;
    const diff = Math.abs(candidate.depthMeters - depthMeters);
    if (diff < bestDiff) {
      best = candidate;
      bestDiff = diff;
    }
  }
  return best;
}
