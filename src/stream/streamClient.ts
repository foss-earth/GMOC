/**
 * Main-thread JIT streaming controller coordinating frustum planning,
 * 4 LRU TileAtlasAllocators (`shallow_t0`, `shallow_t1`, `deep_t0`, `deep_t1`),
 * and the off-main-thread `decode.worker.ts` HTTP Range decoder.
 */

import {
  resolveNearestDepthSlab,
  validateGmocManifest,
  type GmocDepthSlabManifest,
  type GmocManifest,
} from "../format/manifest.js";
import { encodeTileKey, GMOC_TILE_SIZE } from "../format/morton.js";
import {
  planFrustumTiles,
  type FrustumCameraSnapshot,
  type VisibleGeoBounds,
} from "./frustumPlanner.js";
import { TileAtlasAllocator } from "./tileAtlasAllocator.js";
import type {
  WorkerInboundMessage,
  WorkerOutboundMessage,
  WorkerTileSpec,
} from "./decode.worker.js";

/** The 4 fixed GPU slot sets: shallow (t0, t1) and deep (t0, t1). */
export const GMOC_SLOT_SHALLOW_T0 = 0;
export const GMOC_SLOT_SHALLOW_T1 = 1;
export const GMOC_SLOT_DEEP_T0 = 2;
export const GMOC_SLOT_DEEP_T1 = 3;
export type GmocSlotSetId = 0 | 1 | 2 | 3;

export interface GmocStreamSink {
  uploadAtlasTile(
    slotSetId: GmocSlotSetId,
    pixelX: number,
    pixelY: number,
    tileSize: number,
    rgba: Uint8Array,
  ): void;
  uploadPageTable(
    slotSetId: GmocSlotSetId,
    width: number,
    height: number,
    bytes: Uint8Array,
  ): void;
  onTileArrived?(slotSetId: GmocSlotSetId): void;
}

export interface GmocStreamStats {
  readonly residentTiles: number;
  readonly atlasCapacity: number;
  readonly inFlightRequests: number;
  readonly streamedBytes: number;
  readonly rangeRequests: number;
  readonly coalescedRequests: number;
  readonly currentZoomMax: number;
  readonly lastError: string | null;
}

export interface GmocStreamClientOptions {
  /** Number of 64x64 slots per atlas side (16 for desktop = 256 slots, 8 for mobile = 64 slots). */
  readonly slotsPerSide?: number;
  readonly sink: GmocStreamSink;
  readonly onManifestLoaded?: (manifest: GmocManifest) => void;
  /** Request a follow-up frame to refine the first pair of global tiles, even when paused. */
  readonly onInitialCoverage?: () => void;
  readonly onError?: (message: string) => void;
  readonly createWorker?: () => Worker;
  readonly fetchFn?: typeof fetch;
}

export interface GmocSyncViewInput {
  readonly camera: FrustumCameraSnapshot;
  readonly shallowDepthMeters: number;
  readonly deepDepthMeters: number;
  readonly dualDepth: boolean;
  readonly timeIndexFloat: number;
}

export interface GmocStreamClient {
  loadManifest(manifestUrl: string): Promise<GmocManifest>;
  getManifest(): GmocManifest | null;
  getActiveSlabs(): {
    readonly shallow: GmocDepthSlabManifest | null;
    readonly deep: GmocDepthSlabManifest | null;
    readonly t0: number;
    readonly t1: number;
    readonly timeFrac: number;
  };
  syncView(input: GmocSyncViewInput): VisibleGeoBounds | null;
  suspend(): void;
  /** Retrieve a decoded tile from main-thread cache for WebGL1 CPU fallback advection (if stored). */
  getCpuTileSnapshot?(slotSetId: GmocSlotSetId): {
    readonly allocator: TileAtlasAllocator;
    readonly tiles: ReadonlyMap<number, Uint8Array>;
  };
  getStats(): GmocStreamStats;
  dispose(): void;
}

interface SlotBindingState {
  readonly id: GmocSlotSetId;
  readonly allocator: TileAtlasAllocator;
  packUrl: string;
  timestep: number;
  generation: number;
  inFlight: number;
  lastPlanSig: string;
  readonly residentKeys: Set<number>;
  /** Optional small CPU copy kept only when WebGL1 CPU fallback requests it. */
  readonly cpuTiles: Map<number, Uint8Array>;
}

export function createGmocStreamClient(options: GmocStreamClientOptions): GmocStreamClient {
  const slotsPerSide = options.slotsPerSide ?? 16;
  const fetchFn = options.fetchFn ?? fetch.bind(globalThis);
  let disposed = false;
  let manifest: GmocManifest | null = null;
  let manifestRequest: AbortController | null = null;
  let opening = true;
  let manifestBaseUrl = "";
  let keepCpuCopies = false;

  let activeShallow: GmocDepthSlabManifest | null = null;
  let activeDeep: GmocDepthSlabManifest | null = null;
  let activeT0 = 0;
  let activeT1 = 0;
  let activeTimeFrac = 0;

  let streamedBytes = 0;
  let rangeRequests = 0;
  let coalescedRequests = 0;
  let currentZoomMax = 0;
  let lastError: string | null = null;

  const slotStates: SlotBindingState[] = ([0, 1, 2, 3] as GmocSlotSetId[]).map(id => ({
    id,
    allocator: new TileAtlasAllocator({ slotsPerSide, tileSize: GMOC_TILE_SIZE, pageTableZoom: 4 }),
    packUrl: "",
    timestep: -1,
    generation: 0,
    inFlight: 0,
    lastPlanSig: "",
    residentKeys: new Set<number>(),
    cpuTiles: new Map<number, Uint8Array>(),
  }));

  let worker: Worker | null = null;
  function ensureWorker(): Worker | null {
    if (disposed) return null;
    if (worker) return worker;
    try {
      worker = options.createWorker
        ? options.createWorker()
        : new Worker(new URL("./decode.worker.ts", import.meta.url), { type: "module" });
      worker.addEventListener("message", (event: MessageEvent<WorkerOutboundMessage>) => {
        if (disposed) return;
        handleWorkerMessage(event.data);
      });
      worker.addEventListener("error", (err: ErrorEvent) => {
        if (disposed) return;
        lastError = err.message || "GMOC decode worker error.";
        options.onError?.(lastError);
      });
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
      options.onError?.(lastError);
      return null;
    }
    return worker;
  }

  function postWorker(msg: WorkerInboundMessage): void {
    const w = ensureWorker();
    w?.postMessage(msg);
  }

  function handleWorkerMessage(msg: WorkerOutboundMessage): void {
    if (!msg) return;
    const slotState = slotStates[msg.slotSetId];
    if (!slotState || ("generation" in msg && msg.generation !== slotState.generation)) return;
    if (msg.type === "error") {
      slotState.lastPlanSig = "";
      lastError = msg.message;
      options.onError?.(msg.message);
      return;
    }
    if (msg.type === "complete") {
      slotState.inFlight = 0;
      if (opening && msg.slotSetId === GMOC_SLOT_SHALLOW_T0 && slotState.lastPlanSig) {
        opening = false;
        options.onInitialCoverage?.();
      }
      return;
    }

    if (msg.type === "stats") {
      slotState.inFlight = msg.inFlight;
      streamedBytes += msg.wireBytesDelta;
      rangeRequests += msg.rangeRequestsDelta;
      coalescedRequests += msg.coalescedRequestsDelta;
      return;
    }

    if (msg.type === "tile") {
      const rgba = new Uint8Array(msg.rgba);
      const alloc = slotState.allocator.allocate(
        msg.tileKey,
        msg.z,
        msg.x,
        msg.y,
        msg.z === 0,
      );
      if (!alloc) return;
      if (alloc.evictedTileKey !== null) {
        slotState.residentKeys.delete(alloc.evictedTileKey);
        slotState.cpuTiles.delete(alloc.evictedTileKey);
      }
      slotState.residentKeys.add(msg.tileKey);
      if (keepCpuCopies) {
        slotState.cpuTiles.set(msg.tileKey, rgba);
      }

      options.sink.uploadAtlasTile(
        slotState.id,
        alloc.slot.pixelX,
        alloc.slot.pixelY,
        msg.tileSize,
        rgba,
      );
      if (slotState.allocator.isPageTableDirty) {
        const pt = slotState.allocator.rebuildPageTable();
        options.sink.uploadPageTable(
          slotState.id,
          slotState.allocator.pageTableWidth,
          slotState.allocator.pageTableHeight,
          pt,
        );
      }
      options.sink.onTileArrived?.(slotState.id);
    }
  }

  function resolveUrl(relOrAbs: string, base: string): string {
    try {
      return new URL(relOrAbs, base).href;
    } catch {
      return relOrAbs;
    }
  }

  function cancelSlot(slot: SlotBindingState): void {
    if (!slot.lastPlanSig && !slot.inFlight) return;
    slot.generation++;
    slot.lastPlanSig = "";
    slot.inFlight = 0;
    worker?.postMessage({ type: "cancel", slotSetId: slot.id } satisfies WorkerInboundMessage);
  }

  function syncSlotSet(
    slotState: SlotBindingState,
    slab: GmocDepthSlabManifest,
    timestep: number,
    requests: readonly WorkerTileSpec[],
    planSig: string,
  ): void {
    const packUrl = resolveUrl(slab.packUrl, manifestBaseUrl);
    const tileUrlTemplate = slab.tileUrlTemplate
      ? resolveUrl(slab.tileUrlTemplate, manifestBaseUrl)
      : undefined;

    const changedSource = slotState.packUrl !== packUrl || slotState.timestep !== timestep;
    if (changedSource) {
      slotState.packUrl = packUrl;
      slotState.timestep = timestep;
      slotState.generation++;
      slotState.lastPlanSig = "";
      slotState.allocator.clear();
      slotState.residentKeys.clear();
      slotState.cpuTiles.clear();
      // Push cleared page table so shader never samples stale depth slab during switch
      const emptyPt = slotState.allocator.rebuildPageTable();
      options.sink.uploadPageTable(
        slotState.id,
        slotState.allocator.pageTableWidth,
        slotState.allocator.pageTableHeight,
        emptyPt,
      );
    }

    // An unchanged plan may still be loading or contain omitted dry tiles.
    // Starting it over every 80 ms would starve slow connections indefinitely.
    const sig = `${packUrl}|t=${timestep}|${planSig}`;
    if (sig === slotState.lastPlanSig) return;
    slotState.allocator.beginFrame();
    let allResident = true;
    for (const req of requests) {
      const key = encodeTileKey(req.t, req.z, req.x, req.y);
      if (!slotState.allocator.touch(key)) {
        allResident = false;
      }
    }

    if (allResident) cancelSlot(slotState);
    slotState.lastPlanSig = sig;
    if (allResident) return;

    slotState.generation++;
    postWorker({
      type: "sync",
      generation: slotState.generation,
      slotSetId: slotState.id,
      packUrl,
      wetTileCount: slab.wetTileCount,
      tileUrlTemplate,
      requests,
      residentKeys: Array.from(slotState.residentKeys),
      maxConcurrent: 4,
    });
  }

  return {
    async loadManifest(manifestUrl: string): Promise<GmocManifest> {
      const resolvedUrl =
        typeof globalThis.location !== "undefined"
          ? new URL(manifestUrl, globalThis.location.href).href
          : manifestUrl;
      manifestRequest?.abort();
      const request = new AbortController();
      manifestRequest = request;
      const res = await fetchFn(resolvedUrl, { signal: request.signal });
      if (!res.ok) {
        throw new Error(`Failed to fetch GMOC manifest (${res.status}): ${resolvedUrl}`);
      }
      const text = await res.text();
      streamedBytes += text.length;
      const parsed = validateGmocManifest(JSON.parse(text));
      if (disposed || request.signal.aborted) return parsed;
      manifestRequest = null;
      for (const slot of slotStates) {
        cancelSlot(slot);
        slot.timestep = -1;
      }
      opening = true;
      manifest = parsed;
      manifestBaseUrl = resolvedUrl;
      lastError = null;
      options.onManifestLoaded?.(parsed);
      return parsed;
    },

    getManifest(): GmocManifest | null {
      return manifest;
    },

    getActiveSlabs() {
      return {
        shallow: activeShallow,
        deep: activeDeep,
        t0: activeT0,
        t1: activeT1,
        timeFrac: activeTimeFrac,
      };
    },

    syncView(input: GmocSyncViewInput): VisibleGeoBounds | null {
      if (disposed || !manifest) return null;
      const nT = Math.max(1, manifest.timestamps.length);
      const wrappedT = manifest.periodicLoop
        ? ((input.timeIndexFloat % nT) + nT) % nT
        : Math.max(0, Math.min(nT - 1, input.timeIndexFloat));
      const t0 = Math.floor(wrappedT) % nT;
      const t1 = manifest.periodicLoop ? (t0 + 1) % nT : Math.min(nT - 1, t0 + 1);
      const timeFrac = wrappedT - Math.floor(wrappedT);

      activeT0 = t0;
      activeT1 = t1;
      activeTimeFrac = timeFrac;

      const shallowSlab = resolveNearestDepthSlab(manifest, input.shallowDepthMeters);
      const deepSlab = input.dualDepth
        ? resolveNearestDepthSlab(manifest, input.deepDepthMeters)
        : null;
      activeShallow = shallowSlab;
      activeDeep = opening ? null : deepSlab;

      const plan = planFrustumTiles(input.camera, {
        maxZoom: opening ? 0 : Math.min(manifest.maxZoom, shallowSlab.maxZoom),
        activeTimesteps: [t0],
        prefetchTimestep: null,
      });
      currentZoomMax = plan.maxSelectedZoom;

      // Build compact plan signature from visible tile coordinates
      const planSig = plan.visibleTiles.map(c => `${c.z}/${c.x}/${c.y}`).join(",");

      const buildSpecsForT = (t: number): WorkerTileSpec[] =>
        plan.requests.map(r => ({
          t,
          z: r.z,
          x: r.x,
          y: r.y,
          priority: r.priority,
        }));

      const reqsT0 = buildSpecsForT(t0);
      const primary = slotStates[GMOC_SLOT_SHALLOW_T0]!;
      syncSlotSet(primary, shallowSlab, t0, reqsT0, planSig);
      // A useful surface frame takes just one directory and two roots. Deep
      // flow, the next timestamp and regional detail follow on the next update.
      if (opening) return plan.visibleBounds;
      const reqsT1 = buildSpecsForT(t1);
      if (t1 !== t0) {
        syncSlotSet(slotStates[GMOC_SLOT_SHALLOW_T1]!, shallowSlab, t1, reqsT1, planSig);
      } else {
        // Single-timestep manifest: mirror t0 into t1 or reuse same slot
        syncSlotSet(slotStates[GMOC_SLOT_SHALLOW_T1]!, shallowSlab, t0, reqsT0, planSig);
      }

      if (deepSlab) {
        const deepMaxZoom = Math.min(manifest.maxZoom, deepSlab.maxZoom);
        const shallowMaxZoom = Math.min(manifest.maxZoom, shallowSlab.maxZoom);
        let deepReqsT0 = reqsT0;
        let deepReqsT1 = reqsT1;
        let deepPlanSig = planSig;
        if (deepMaxZoom !== shallowMaxZoom) {
          const deepPlan = planFrustumTiles(input.camera, {
            maxZoom: deepMaxZoom,
            activeTimesteps: [t0],
            prefetchTimestep: null,
          });
          deepPlanSig = deepPlan.visibleTiles.map(c => `${c.z}/${c.x}/${c.y}`).join(",");
          const buildDeepSpecs = (t: number): WorkerTileSpec[] =>
            deepPlan.requests.map(r => ({
              t,
              z: r.z,
              x: r.x,
              y: r.y,
              priority: r.priority,
            }));
          deepReqsT0 = buildDeepSpecs(t0);
          deepReqsT1 = buildDeepSpecs(t1);
        }
        syncSlotSet(slotStates[GMOC_SLOT_DEEP_T0]!, deepSlab, t0, deepReqsT0, deepPlanSig);
        syncSlotSet(
          slotStates[GMOC_SLOT_DEEP_T1]!,
          deepSlab,
          t1 !== t0 ? t1 : t0,
          t1 !== t0 ? deepReqsT1 : deepReqsT0,
          deepPlanSig,
        );
      } else {
        // Cancel any lingering deep slot work when in Single Depth mode
        for (const id of [GMOC_SLOT_DEEP_T0, GMOC_SLOT_DEEP_T1] as const) {
          cancelSlot(slotStates[id]!);
        }
      }

      return plan.visibleBounds;
    },

    getCpuTileSnapshot(slotSetId: GmocSlotSetId) {
      keepCpuCopies = true;
      const s = slotStates[slotSetId]!;
      return { allocator: s.allocator, tiles: s.cpuTiles };
    },

    getStats(): GmocStreamStats {
      const activeSlots = activeDeep ? slotStates : slotStates.slice(0, 2);
      let residentTiles = 0;
      let atlasCapacity = 0;
      let inFlightRequests = 0;
      for (const s of activeSlots) {
        residentTiles += s.allocator.residentCount;
        atlasCapacity += s.allocator.capacity;
        inFlightRequests += s.inFlight;
      }
      return {
        residentTiles,
        atlasCapacity,
        inFlightRequests,
        streamedBytes,
        rangeRequests,
        coalescedRequests,
        currentZoomMax,
        lastError,
      };
    },

    suspend(): void {
      for (const slot of slotStates) cancelSlot(slot);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      manifestRequest?.abort();
      if (worker) {
        try {
          worker.postMessage({ type: "cancel" } satisfies WorkerInboundMessage);
          worker.terminate();
        } catch {
          // Ignore teardown errors
        }
        worker = null;
      }
      for (const s of slotStates) {
        s.allocator.clear();
        s.residentKeys.clear();
        s.cpuTiles.clear();
      }
    },
  };
}
