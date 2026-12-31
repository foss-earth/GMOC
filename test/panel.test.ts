// @vitest-environment jsdom
import { describe, expect, it, vi } from "vitest";
import { defaultGmocState, type GmocManifest, type GmocState, type GmocTelemetry } from "../src/index.js";
import { createGmocPanel } from "../src/panel/createGmocPanel.js";

const SAMPLE_MANIFEST: GmocManifest = {
  schemaVersion: 1,
  datasetId: "test-fixture",
  title: "Test Fixture",
  source: "NASA ECCO2",
  attribution: "Ocean velocity, temperature & salinity derived from NASA ECCO / ECCO2 (MITgcm).",
  generatedAt: "2026-12-31T00:00:00Z",
  tileSize: 64,
  apron: 1,
  maxZoom: 3,
  timestamps: ["2023-01-15", "2023-04-15", "2023-07-15", "2023-10-15"],
  periodicLoop: true,
  depths: [
    { depthMeters: 5, packUrl: "./depth-0005m.gmocpack", vMax: 2.5, tRange: { min: -2, max: 32 }, sRange: { min: 30, max: 38 }, maxZoom: 3 },
    { depthMeters: 600, packUrl: "./depth-0600m.gmocpack", vMax: 0.95, tRange: { min: -1, max: 17 }, sRange: { min: 33, max: 36.4 }, maxZoom: 3 },
    { depthMeters: 1500, packUrl: "./depth-1500m.gmocpack", vMax: 0.42, tRange: { min: -0.5, max: 8.5 }, sRange: { min: 34.2, max: 35.5 }, maxZoom: 3 },
    { depthMeters: 4000, packUrl: "./depth-4000m.gmocpack", vMax: 0.25, tRange: { min: -1, max: 3 }, sRange: { min: 34.5, max: 35 }, maxZoom: 3 },
  ],
};

describe("createGmocPanel UI contract", () => {
  it("renders master toggle, playback, presets, depth/appearance controls, and collapsible telemetry", () => {
    let state: GmocState = defaultGmocState();
    const onFlyTo = vi.fn();
    const telemetry: GmocTelemetry = {
      backend: "webgpu",
      activeParticles: 65536,
      trailVertices: 16,
      residentTiles: 18,
      atlasCapacity: 512,
      inFlightRequests: 0,
      streamedBytes: 48_000,
      rangeRequests: 4,
      coalescedRequests: 2,
      currentZoomMax: 2,
      datasetTitle: SAMPLE_MANIFEST.title,
      attribution: SAMPLE_MANIFEST.attribution,
      lastError: null,
    };

    const panel = createGmocPanel({
      document,
      getState: () => state,
      setState: partial => { state = { ...state, ...partial }; },
      getManifest: () => SAMPLE_MANIFEST,
      getTelemetry: () => telemetry,
      onFlyTo,
      telemetryIntervalMs: 60_000,
    });

    // Enable toggle starts off
    const enableInput = panel.element.querySelector<HTMLInputElement>('[data-gmoc-control="enabled"]')!;
    expect(enableInput.checked).toBe(false);

    // Click AMOC 3D Conveyor preset -> enables GMOC, selects dual depth 5m/1500m, amoc palette, and flies camera
    const amocBtn = panel.element.querySelector<HTMLButtonElement>('[data-gmoc-preset="amoc-3d-conveyor"]')!;
    amocBtn.click();
    expect(state.enabled).toBe(true);
    expect(state.mode).toBe("dual");
    expect(state.depthMeters).toBe(5);
    expect(state.deepDepthMeters).toBe(1500);
    expect(state.colorBy).toBe("amoc");
    expect(onFlyTo).toHaveBeenCalledTimes(1);

    // Pause button toggles playing
    const playBtn = panel.element.querySelector<HTMLButtonElement>('[data-gmoc-control="playing"]')!;
    expect(playBtn.textContent).toBe("Pause");
    playBtn.click();
    expect(state.playing).toBe(false);
    expect(playBtn.textContent).toBe("Play");

    // Telemetry shows backend, particles, tiles, streamed bytes, attribution
    expect(panel.element.querySelector('[data-gmoc-stat="backend"]')?.textContent).toBe("WebGPU");
    expect(panel.element.querySelector('[data-gmoc-stat="tiles"]')?.textContent).toBe("18 / 512");
    expect(panel.element.textContent).toContain("NASA ECCO / ECCO2");

    panel.dispose();
  });
});
