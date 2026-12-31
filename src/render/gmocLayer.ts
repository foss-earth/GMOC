/**
 * Lifecycle orchestrator (`createGmocLayer`) uniting:
 * - Backend dispatch (WebGPU compute -> WebGL2 1-row RTT -> WebGL1 fallback)
 * - Fixed-memory GPU Tile Atlas + 2 KB Page Table
 * - Worker-backed frustum-only JIT `.gmocpack` Range streamer
 * - Render-on-demand compliance (0 draws/sec when paused or disabled)
 * - Named profiler timings (`gmoc.stream`, `gmoc.advect`, `gmoc.render`)
 */

import type { Camera } from "@babylonjs/core/Cameras/camera.js";
import { Matrix, Vector3 } from "@babylonjs/core/Maths/math.vector.js";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode.js";
import type { Scene } from "@babylonjs/core/scene.js";
import {
  defaultGmocState,
  type GmocBackendKind,
  type GmocColorBy,
  type GmocDensityTier,
  type GmocManifest,
  type GmocSpeedPreset,
  type GmocState,
  type GmocTelemetry,
} from "../format/manifest.js";
import {
  createGmocStreamClient,
  type GmocStreamClient,
} from "../stream/streamClient.js";
import type { FrustumCameraSnapshot, VisibleGeoBounds } from "../stream/frustumPlanner.js";
import { createGmocAtlasResources, type GmocAtlasGpuResources } from "./atlasResources.js";
import {
  IDENTITY_PANINI_PLANE,
  IDENTITY_PANINI_SHAPE,
  type GmocBackendRenderer,
  type GmocPaniniPort,
} from "./backendContract.js";
import { createGmocScalarOverlay, type GmocScalarOverlay } from "./scalarOverlay.js";
import { createWebGpuGmocRenderer } from "./webgpu/webgpuRenderer.js";
import { createWebGl2GmocRenderer } from "./webgl2/webgl2Renderer.js";
import { createWebGl1FallbackGmocRenderer } from "./webgl1/workerFallbackRenderer.js";

const EARTH_RADIUS_M = 6_378_137.0;
const WORLD_LAYER_MASK = 0x0fffffff;

export interface GmocProfilerPort {
  clock(): number;
  add(section: string, startedClock: number): void;
}

export interface GmocFrameContext {
  readonly nowMs: number;
  readonly camera: Camera | null;
  readonly worldMatrix?: Matrix | null;
  readonly viewportWidthCss?: number;
  readonly viewportHeightCss?: number;
}

export interface GmocLayerOptions {
  readonly scene: Scene;
  readonly parent?: TransformNode | null;
  readonly layerMask?: number;
  readonly initialState?: Partial<GmocState>;
  readonly mobile?: boolean;
  readonly profiler?: GmocProfilerPort | null;
  readonly panini?: GmocPaniniPort | null;
  readonly requestRender: () => void;
  readonly onContinuousChange?: (continuous: boolean) => void;
  readonly onManifestLoaded?: (manifest: GmocManifest) => void;
  readonly onStateChange?: (state: GmocState) => void;
  readonly onError?: (message: string) => void;
  readonly fetchFn?: typeof fetch;
  readonly createWorker?: () => Worker;
}

export interface GmocLayerHandle {
  getState(): GmocState;
  setState(partial: Partial<GmocState>): void;
  getManifest(): GmocManifest | null;
  getTelemetry(): GmocTelemetry;
  /** True while GMOC requires continuous frame presentation (enabled && playing, or initial warm-up). */
  needsContinuousRender(): boolean;
  /** Call once per rendered frame from the host's globe frame lifecycle. */
  update(context: GmocFrameContext): void;
  dispose(): void;
}

function detectBackend(scene: Scene): GmocBackendKind {
  const engine = scene.getEngine();
  if (engine.isWebGPU) return "webgpu";
  const glVer = (engine as { webGLVersion?: number }).webGLVersion ?? 2;
  return glVer >= 2 ? "webgl2" : "webgl1";
}

function detectMobile(): boolean {
  if (typeof navigator === "undefined") return false;
  return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
}

function particleBudgetFor(
  backend: GmocBackendKind,
  density: GmocDensityTier,
  isMobile: boolean,
): { count: number; trailVertices: number } {
  if (backend === "webgpu") {
    if (density === "low") return { count: 16_384, trailVertices: 12 };
    if (density === "medium") return { count: 32_768, trailVertices: 14 };
    if (density === "high") return { count: 65_536, trailVertices: 16 };
    return isMobile ? { count: 24_576, trailVertices: 12 } : { count: 65_536, trailVertices: 16 };
  }
  if (backend === "webgl2") {
    if (density === "low") return { count: 8_192, trailVertices: 10 };
    if (density === "medium") return { count: 16_384, trailVertices: 12 };
    if (density === "high") return { count: 32_768, trailVertices: 12 };
    return isMobile ? { count: 12_288, trailVertices: 10 } : { count: 32_768, trailVertices: 12 };
  }
  if (density === "low") return { count: 1_024, trailVertices: 6 };
  if (density === "high") return { count: 3_072, trailVertices: 8 };
  return { count: 2_048, trailVertices: 8 };
}

function colorModeToIndex(colorBy: GmocColorBy): number {
  switch (colorBy) {
    case "depth": return 0;
    case "amoc": return 1;
    case "temperature": return 2;
    case "salinity": return 3;
    case "speed": return 4;
  }
}

function speedMultiplier(speed: GmocSpeedPreset): number {
  switch (speed) {
    case "slow": return 0.5;
    case "normal": return 1.0;
    case "fast": return 2.0;
  }
}

function splitFloat64(value: number): [number, number] {
  const hi = Math.fround(value);
  return [hi, value - hi];
}

export function createGmocLayer(options: GmocLayerOptions): GmocLayerHandle {
  const { scene, requestRender } = options;
  const parent = options.parent ?? null;
  const layerMask = options.layerMask ?? WORLD_LAYER_MASK;
  const isMobile = options.mobile ?? detectMobile();
  const backend = detectBackend(scene);
  const profiler = options.profiler ?? null;
  const paniniPort = options.panini ?? null;

  let state: GmocState = {
    ...defaultGmocState(),
    ...options.initialState,
  };

  let disposed = false;
  let continuousActive = false;
  let loadedDataUrl = "";
  let manifestPromise: Promise<GmocManifest> | null = null;
  let lastError: string | null = null;
  let lastUpdateMs = 0;
  let lastStreamSyncMs = -Infinity;
  let tileArrivalBurstFrames = 0;

  let atlas: GmocAtlasGpuResources | null = null;
  let stream: GmocStreamClient | null = null;
  let renderer: GmocBackendRenderer | null = null;
  let scalarOverlay: GmocScalarOverlay | null = null;
  let currentDensity: GmocDensityTier = state.density;
  let lastVisibleBounds: VisibleGeoBounds = {
    lonMinRad: -Math.PI,
    lonMaxRad: Math.PI,
    latMinRad: -1.42,
    latMaxRad: 1.42,
    globalWrap: true,
    centerDir: [0.8, -0.5, 0.3],
    coneHalfAngleRad: Math.PI * 0.5,
  };

  // Scratch vectors/matrices for zero-GC per-frame updates
  const prevForward = new Vector3(0, 0, -1);
  let hasPrevForward = false;
  const curForward = new Vector3();
  const localForwardLh = new Vector3(0, 0, 1);
  const localForwardRh = new Vector3(0, 0, -1);
  const eyeWorld = new Vector3();
  const eyeEcef = new Vector3();
  const invWorldMat = new Matrix();
  const worldViewMat = new Matrix();
  const viewProjRTE = new Matrix();

  function syncContinuousMode(): void {
    const want = !disposed && state.enabled && (state.playing || tileArrivalBurstFrames > 0);
    if (want === continuousActive) return;
    continuousActive = want;
    options.onContinuousChange?.(want);
  }

  function ensureResources(): void {
    if (disposed || atlas) return;
    const slotsPerSide = isMobile ? 8 : 16;
    atlas = createGmocAtlasResources(scene, { slotsPerSide });
    stream = createGmocStreamClient({
      slotsPerSide,
      fetchFn: options.fetchFn,
      createWorker: options.createWorker,
      sink: {
        uploadAtlasTile(slotSetId, px, py, tileSize, rgba) {
          atlas?.uploadAtlasTile(slotSetId, px, py, tileSize, rgba);
        },
        uploadPageTable(slotSetId, w, h, bytes) {
          atlas?.uploadPageTable(slotSetId, w, h, bytes);
        },
        onTileArrived() {
          if (disposed || !state.enabled) return;
          // Paint immediately on arrival; warm up 2 frames if paused so particles populate newly-loaded tiles
          tileArrivalBurstFrames = Math.max(tileArrivalBurstFrames, state.playing ? 0 : 2);
          syncContinuousMode();
          requestRender();
        },
      },
      onManifestLoaded(manifest) {
        if (disposed) return;
        lastStreamSyncMs = -Infinity;
        lastError = null;
        options.onManifestLoaded?.(manifest);
        renderer?.resetParticles();
        tileArrivalBurstFrames = Math.max(tileArrivalBurstFrames, 3);
        syncContinuousMode();
        requestRender();
      },
      onInitialCoverage() {
        if (disposed || !state.enabled) return;
        lastStreamSyncMs = -Infinity;
        requestRender();
      },
      onError(message) {
        lastError = message;
        options.onError?.(message);
      },
    });
    scalarOverlay = createGmocScalarOverlay({
      scene,
      atlas,
      parent,
      layerMask,
      paniniVertexGlsl: paniniPort?.vertexGlsl,
      paniniVertexWgsl: paniniPort?.vertexWgsl,
    });
    rebuildBackendRenderer();
  }

  function rebuildBackendRenderer(): void {
    if (!atlas || !stream) return;
    renderer?.dispose();
    currentDensity = state.density;
    const budget = particleBudgetFor(backend, state.density, isMobile);
    if (backend === "webgpu") {
      renderer = createWebGpuGmocRenderer({
        scene,
        atlas,
        particleCount: budget.count,
        trailVertices: budget.trailVertices,
        parent,
        layerMask,
        paniniVertexWgsl: paniniPort?.vertexWgsl,
      });
    } else if (backend === "webgl2") {
      renderer = createWebGl2GmocRenderer({
        scene,
        atlas,
        particleCount: budget.count,
        trailVertices: budget.trailVertices,
        parent,
        layerMask,
        paniniVertexGlsl: paniniPort?.vertexGlsl,
      });
    } else {
      renderer = createWebGl1FallbackGmocRenderer({
        scene,
        stream,
        particleCount: budget.count,
        trailVertices: budget.trailVertices,
        parent,
        layerMask,
        paniniVertexGlsl: paniniPort?.vertexGlsl,
      });
    }
    renderer.setVisible(state.enabled);
    scalarOverlay?.setVisible(state.enabled && state.scalarOverlay);
  }

  function ensureManifestLoaded(): void {
    if (!state.enabled || disposed) return;
    ensureResources();
    if (!stream || !state.dataUrl) return;
    if (loadedDataUrl === state.dataUrl && (stream.getManifest() || manifestPromise)) return;
    loadedDataUrl = state.dataUrl;
    const pending = stream.loadManifest(state.dataUrl);
    manifestPromise = pending;
    void pending.catch((err: unknown) => {
      if (disposed || pending !== manifestPromise) return;
      manifestPromise = null;
      lastError = err instanceof Error ? err.message : String(err);
      options.onError?.(lastError);
    });
  }

  function computeCameraData(
    camera: Camera,
    worldMatrix: Matrix | null | undefined,
    dtSec: number,
    viewportWidthCss: number,
    viewportHeightCss: number,
  ): {
    snapshot: FrustumCameraSnapshot;
    camEcefHi: [number, number, number];
    camEcefLo: [number, number, number];
    camAltM: number;
  } {
    const viewMat = camera.getViewMatrix();
    const projMat = camera.getProjectionMatrix();

    eyeWorld.copyFrom(camera.globalPosition ?? camera.position);
    camera.getDirectionToRef(scene.useRightHandedSystem ? localForwardRh : localForwardLh, curForward);
    curForward.normalize();

    if (worldMatrix) {
      worldMatrix.invertToRef(invWorldMat);
      Vector3.TransformCoordinatesToRef(eyeWorld, invWorldMat, eyeEcef);
      Vector3.TransformNormalToRef(curForward, invWorldMat, curForward);
      curForward.normalize();
      worldMatrix.multiplyToRef(viewMat, worldViewMat);
    } else {
      eyeEcef.copyFrom(eyeWorld);
      worldViewMat.copyFrom(viewMat);
    }

    // Zero translation of worldViewMat for camera-relative (RTE) float32 precision
    worldViewMat.setTranslationFromFloats(0, 0, 0);
    worldViewMat.multiplyToRef(projMat, viewProjRTE);

    let angularVel = 0;
    if (hasPrevForward && dtSec > 1e-4) {
      const d = Math.max(-1, Math.min(1, Vector3.Dot(prevForward, curForward)));
      angularVel = Math.acos(d) / dtSec;
    }
    prevForward.copyFrom(curForward);
    hasPrevForward = true;

    const [hx, lx] = splitFloat64(eyeEcef.x);
    const [hy, ly] = splitFloat64(eyeEcef.y);
    const [hz, lz] = splitFloat64(eyeEcef.z);
    const camAltM = Math.max(500, Math.hypot(eyeEcef.x, eyeEcef.y, eyeEcef.z) - EARTH_RADIUS_M);

    return {
      snapshot: {
        eyeEcef: { x: eyeEcef.x, y: eyeEcef.y, z: eyeEcef.z },
        forwardEcef: { x: curForward.x, y: curForward.y, z: curForward.z },
        viewProjectionRTE: viewProjRTE.m,
        fovYRad: camera.fov || 0.8,
        viewportWidthCss,
        viewportHeightCss,
        angularVelocityRadPerSec: angularVel,
      },
      camEcefHi: [hx, hy, hz],
      camEcefLo: [lx, ly, lz],
      camAltM,
    };
  }

  if (state.enabled) {
    ensureManifestLoaded();
    syncContinuousMode();
  }

  return {
    getState(): GmocState {
      return state;
    },

    setState(partial: Partial<GmocState>): void {
      if (disposed) return;
      const prev = state;
      const next: GmocState = { ...prev, ...partial };
      state = next;

      const enabledChanged = next.enabled !== prev.enabled;
      const depthChanged =
        next.mode !== prev.mode ||
        next.depthMeters !== prev.depthMeters ||
        next.deepDepthMeters !== prev.deepDepthMeters;
      const densityChanged = next.density !== prev.density;
      const dataUrlChanged = next.dataUrl !== prev.dataUrl;

      if (next.enabled) {
        if (enabledChanged || next.timeIndex !== prev.timeIndex) lastStreamSyncMs = -Infinity;
        ensureManifestLoaded();
        if (densityChanged && currentDensity !== next.density) {
          rebuildBackendRenderer();
        }
        renderer?.setVisible(true);
        scalarOverlay?.setVisible(next.scalarOverlay);
        if (depthChanged || dataUrlChanged) {
          renderer?.resetParticles();
          lastStreamSyncMs = -Infinity;
          tileArrivalBurstFrames = Math.max(tileArrivalBurstFrames, 2);
        }
        if (!next.playing) {
          tileArrivalBurstFrames = 0;
        }
        if (enabledChanged || next.playing !== prev.playing || depthChanged || next.colorBy !== prev.colorBy || next.scalarOverlay !== prev.scalarOverlay || next.trailLength !== prev.trailLength || next.timeIndex !== prev.timeIndex) {
          requestRender();
        }
      } else {
        if (enabledChanged) stream?.suspend();
        renderer?.setVisible(false);
        scalarOverlay?.setVisible(false);
        tileArrivalBurstFrames = 0;
        if (enabledChanged) requestRender();
      }

      syncContinuousMode();
      options.onStateChange?.(state);
    },

    getManifest(): GmocManifest | null {
      return stream?.getManifest() ?? null;
    },

    getTelemetry(): GmocTelemetry {
      const sStats = stream?.getStats();
      const manifest = stream?.getManifest();
      return {
        backend: renderer ? renderer.backend : "none",
        activeParticles: state.enabled && renderer ? renderer.particleCount : 0,
        trailVertices: state.enabled && renderer ? renderer.trailVertices : 0,
        residentTiles: sStats?.residentTiles ?? 0,
        atlasCapacity: sStats?.atlasCapacity ?? 0,
        inFlightRequests: sStats?.inFlightRequests ?? 0,
        streamedBytes: sStats?.streamedBytes ?? 0,
        rangeRequests: sStats?.rangeRequests ?? 0,
        coalescedRequests: sStats?.coalescedRequests ?? 0,
        currentZoomMax: sStats?.currentZoomMax ?? 0,
        datasetTitle: manifest?.title ?? "Not loaded",
        attribution:
          manifest?.attribution ??
          "Ocean velocity, temperature & salinity derived from NASA ECCO / ECCO2 (MITgcm).",
        lastError: lastError ?? sStats?.lastError ?? null,
      };
    },

    needsContinuousRender(): boolean {
      return !disposed && state.enabled && (state.playing || tileArrivalBurstFrames > 0);
    },

    update(context: GmocFrameContext): void {
      if (disposed || !state.enabled) return;
      const camera = context.camera;
      if (!camera) return;

      ensureManifestLoaded();
      if (!renderer || !stream) return;

      const dtMs = lastUpdateMs > 0 ? Math.max(4, Math.min(50, context.nowMs - lastUpdateMs)) : 16.67;
      lastUpdateMs = context.nowMs;
      const dtSec = dtMs / 1000;

      const engine = scene.getEngine();
      const renderW = Math.max(1, engine.getRenderWidth());
      const renderH = Math.max(1, engine.getRenderHeight());
      const dpr = Math.max(1, engine.getHardwareScalingLevel ? 1 / engine.getHardwareScalingLevel() : 1);
      const viewportWidthCss = context.viewportWidthCss ?? renderW / dpr;
      const viewportHeightCss = context.viewportHeightCss ?? renderH / dpr;

      const camData = computeCameraData(
        camera,
        context.worldMatrix,
        dtSec,
        viewportWidthCss,
        viewportHeightCss,
      );

      // Advance monthly climatology clock slowly while playing (~6 sec per month at Normal speed)
      const spdMult = speedMultiplier(state.speed);
      const manifest = stream.getManifest();
      if (state.playing && manifest && manifest.timestamps.length > 1) {
        const nT = manifest.timestamps.length;
        const nextT = (state.timeIndex + dtSec * 0.16 * spdMult) % nT;
        state = { ...state, timeIndex: nextT };
      }

      // 1. Stream planning (throttled to <= 12 Hz on steady playback, immediate on depth/view shift)
      const tStreamStart = profiler?.clock() ?? 0;
      if (context.nowMs - lastStreamSyncMs >= 80) {
        lastStreamSyncMs = context.nowMs;
        const bounds = stream.syncView({
          camera: camData.snapshot,
          shallowDepthMeters: state.depthMeters,
          deepDepthMeters: state.deepDepthMeters,
          dualDepth: state.mode === "dual",
          timeIndexFloat: state.timeIndex,
        });
        if (bounds) lastVisibleBounds = bounds;
      }
      if (profiler) profiler.add("gmoc.stream", tStreamStart);

      const slabs = stream.getActiveSlabs();
      const shallowVMax = slabs.shallow?.vMax ?? 2.5;
      const deepVMax = slabs.deep?.vMax ?? 0.42;

      // Altitude-adaptive offset above WGS84 ocean prevents z-fighting from 10 km to 25,000 km
      const shallowAltOffsetM = Math.max(40, Math.min(24_000, camData.camAltM * 0.0014));
      const deepAltOffsetM = shallowAltOffsetM * 0.62;

      // Altitude-adaptive advection step so currents keep Perpetual Ocean 2 visual length from orbit to eddies.
      // Clamp dtSec <= 25 ms so low-FPS software renderers never overshoot coastlines with giant jumps.
      const advectDtSec = Math.min(0.025, dtSec);
      const altScale = Math.max(0.22, Math.min(4.2, camData.camAltM / 3_200_000));
      const dtSimSeconds = 3600 * 3.0 * advectDtSec * 60 * altScale * spdMult;
      const ribbonWidthPx = Math.max(1.2, Math.min(3.4, 1.55 + 0.35 * Math.log10(Math.max(100_000, camData.camAltM) / 100_000))) * dpr;

      const advectThisFrame = state.playing || tileArrivalBurstFrames > 0;
      if (!state.playing && tileArrivalBurstFrames > 0) {
        tileArrivalBurstFrames--;
        syncContinuousMode();
      }

      // 2. GPU advection + ribbon uniform update
      const panini = paniniPort?.getUniforms(scene) ?? { shape: IDENTITY_PANINI_SHAPE, plane: IDENTITY_PANINI_PLANE };
      const tAdvectStart = profiler?.clock() ?? 0;
      renderer.stepAndUpdate({
        advect: advectThisFrame,
        dtSimSeconds,
        advectScale: 1.0,
        timeFrac: slabs.timeFrac,
        dualDepth: slabs.deep !== null,
        shallowVMax,
        deepVMax,
        visibleBounds: lastVisibleBounds,
        viewProjRTE,
        paniniShape: panini.shape,
        paniniPlane: panini.plane,
        camEcefHi: camData.camEcefHi,
        camEcefLo: camData.camEcefLo,
        shallowAltOffsetM,
        deepAltOffsetM,
        viewportWidthPx: renderW,
        viewportHeightPx: renderH,
        ribbonWidthPx,
        trailLengthScale: Math.max(0.4, Math.min(1.8, state.trailLength)) / 1.4,
        colorModeIndex: colorModeToIndex(state.colorBy),
        opacity: 0.92,
      });
      if (profiler) profiler.add("gmoc.advect", tAdvectStart);

      // 3. Optional sea-surface scalar tint overlay underneath ribbons
      const tRenderStart = profiler?.clock() ?? 0;
      if (scalarOverlay) {
        scalarOverlay.setVisible(state.scalarOverlay);
        if (state.scalarOverlay) {
          scalarOverlay.update({
            viewProjRTE,
            paniniShape: panini.shape,
            paniniPlane: panini.plane,
            camEcefHi: camData.camEcefHi,
            camEcefLo: camData.camEcefLo,
            altOffsetM: Math.max(600, deepAltOffsetM * 0.72),
            colorModeIndex: colorModeToIndex(state.colorBy),
            timeFrac: slabs.timeFrac,
            opacity: 0.24,
          });
        }
      }
      if (profiler) profiler.add("gmoc.render", tRenderStart);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (continuousActive) {
        continuousActive = false;
        options.onContinuousChange?.(false);
      }
      renderer?.dispose();
      renderer = null;
      scalarOverlay?.dispose();
      scalarOverlay = null;
      stream?.dispose();
      stream = null;
      atlas?.dispose();
      atlas = null;
    },
  };
}
