/**
 * Curated 1-click camera + ocean visualization presets matching NASA SVS Perpetual Ocean 2
 * and key Global Meridional Overturning Circulation (GMOC / AMOC) features.
 */

import type { GmocColorBy, GmocDepthMode } from "../format/manifest.js";

export interface GmocCameraTarget {
  readonly latDeg: number;
  readonly lonDeg: number;
  readonly zoomMeters: number;
  readonly headingDeg: number;
  readonly pitchDeg: number;
}

export interface GmocPreset {
  readonly id: string;
  readonly label: string;
  readonly shortLabel: string;
  readonly description: string;
  readonly mode: GmocDepthMode;
  readonly depthMeters: number;
  readonly deepDepthMeters: number;
  readonly colorBy: GmocColorBy;
  readonly camera: GmocCameraTarget;
}

export const GMOC_PRESETS: readonly GmocPreset[] = Object.freeze([
  {
    id: "global-perpetual-ocean",
    label: "Global Perpetual Ocean",
    shortLabel: "Global",
    description: "Orbital view of global shallow (<600 m) and deep (>=600 m) ocean circulation in NASA Beauty palette.",
    mode: "dual",
    depthMeters: 5,
    deepDepthMeters: 1500,
    colorBy: "depth",
    camera: { latDeg: 14, lonDeg: -38, zoomMeters: 14_500_000, headingDeg: 0, pitchDeg: 88 },
  },
  {
    id: "amoc-3d-conveyor",
    label: "AMOC 3D Conveyor",
    shortLabel: "AMOC",
    description: "North Atlantic oblique view contrasting warm northward Gulf Stream (5 m) over cold southward NADW (1500 m).",
    mode: "dual",
    depthMeters: 5,
    deepDepthMeters: 1500,
    colorBy: "amoc",
    camera: { latDeg: 38, lonDeg: -50, zoomMeters: 5_200_000, headingDeg: 22, pitchDeg: 58 },
  },
  {
    id: "gulf-stream-eddies",
    label: "Gulf Stream Eddies",
    shortLabel: "Gulf Stream",
    description: "Cape Hatteras to Grand Banks mesoscale warm- and cold-core eddies at 5 m colored by temperature.",
    mode: "single",
    depthMeters: 5,
    deepDepthMeters: 1500,
    colorBy: "temperature",
    camera: { latDeg: 37.5, lonDeg: -66.5, zoomMeters: 2_300_000, headingDeg: 0, pitchDeg: 78 },
  },
  {
    id: "agulhas-retroflection",
    label: "Agulhas Retroflection",
    shortLabel: "Agulhas",
    description: "South African Agulhas Current looping back into the Indian Ocean while shedding rings into the South Atlantic.",
    mode: "single",
    depthMeters: 5,
    deepDepthMeters: 1500,
    colorBy: "depth",
    camera: { latDeg: -36.5, lonDeg: 21.5, zoomMeters: 2_800_000, headingDeg: 0, pitchDeg: 76 },
  },
  {
    id: "kuroshio-extension",
    label: "Kuroshio Extension",
    shortLabel: "Kuroshio",
    description: "Western North Pacific Kuroshio jet separating off Japan into mesoscale meanders colored by temperature.",
    mode: "single",
    depthMeters: 5,
    deepDepthMeters: 1500,
    colorBy: "temperature",
    camera: { latDeg: 35.0, lonDeg: 145.5, zoomMeters: 2_600_000, headingDeg: 0, pitchDeg: 76 },
  },
  {
    id: "antarctic-circumpolar",
    label: "Antarctic Circumpolar",
    shortLabel: "ACC",
    description: "Southern Ocean Antarctic Circumpolar Current at 300 m colored by speed.",
    mode: "single",
    depthMeters: 300,
    deepDepthMeters: 2500,
    colorBy: "speed",
    camera: { latDeg: -56.0, lonDeg: -62.0, zoomMeters: 5_600_000, headingDeg: 0, pitchDeg: 72 },
  },
]);
