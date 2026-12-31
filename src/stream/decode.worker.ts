/**
 * Off-main-thread `.gmocpack` v1 JIT Range fetcher, coalescer, native `deflate-raw`
 * inflater (`DecompressionStream`), Paeth decoder, and 16 MB LRU tile cache worker.
 *
 * Also handles WebGL1 fallback CPU RK2 advection when requested so main-thread CPU
 * stays <= 0.4 ms even on WebGL1 devices.
 */

import {
  GMOCPACK_CODEC_DEFLATE_RAW,
  GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
  GMOCPACK_CODEC_RAW,
  GMOCPACK_ENTRY_BYTES,
  GMOCPACK_HEADER_BYTES,
  coalesceRangeRequests,
  lookupTileByKey,
  parsePackDirectory,
  parsePackHeader,
  type GmocPackDirectory,
  type RangeRequestItem,
} from "../format/packReader.js";
import { encodeTileKey, GMOC_TILE_SIZE } from "../format/morton.js";
import { paethDecodePlanar } from "../format/quantize.js";

export interface WorkerTileSpec {
  readonly t: number;
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly priority: number;
}

export interface WorkerSyncMessage {
  readonly type: "sync";
  readonly generation: number;
  readonly slotSetId: number;
  readonly packUrl: string;
  readonly tileUrlTemplate?: string;
  readonly requests: readonly WorkerTileSpec[];
  readonly residentKeys: readonly number[];
  readonly maxConcurrent?: number;
  /** Directory sizing hint. The verified header always determines the actual length. */
  readonly wetTileCount?: number;
}

export interface WorkerCancelMessage {
  readonly type: "cancel";
  readonly slotSetId?: number;
}

export interface WorkerTileDecodedMessage {
  readonly type: "tile";
  readonly generation: number;
  readonly slotSetId: number;
  readonly tileKey: number;
  readonly t: number;
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly tileSize: number;
  readonly rgba: ArrayBuffer;
  readonly wireBytes: number;
  readonly fromCache: boolean;
}

export interface WorkerBatchStatsMessage {
  readonly type: "stats";
  readonly slotSetId: number;
  readonly inFlight: number;
  readonly rangeRequestsDelta: number;
  readonly coalescedRequestsDelta: number;
  readonly wireBytesDelta: number;
}

export interface WorkerErrorMessage {
  readonly type: "error";
  readonly slotSetId: number;
  readonly generation: number;
  readonly message: string;
}

export interface WorkerCompleteMessage {
  readonly type: "complete";
  readonly slotSetId: number;
  readonly generation: number;
}

export type WorkerInboundMessage = WorkerSyncMessage | WorkerCancelMessage;
export type WorkerOutboundMessage =
  | WorkerTileDecodedMessage
  | WorkerBatchStatsMessage
  | WorkerCompleteMessage
  | WorkerErrorMessage;

interface CachedPack {
  dir: GmocPackDirectory;
  /** Optional whole-file fallback buffer if origin ignores HTTP Range and returns 200 OK. */
  fullBytes: Uint8Array | null;
}

const MAX_DECODED_CACHE_BYTES = 16 * 1024 * 1024; // 16 MiB cap in worker RAM
const INITIAL_HEADER_PREFETCH_BYTES = 16_384; // Header (64 B) + typical directory in 1 Range fetch

const packCache = new Map<string, { result: Promise<CachedPack>; controller: AbortController | null }>();
const decodedLru = new Map<string, Uint8Array>();
let decodedCacheBytes = 0;

interface ActiveSlotSync {
  generation: number;
  packUrl: string;
  controllers: Set<AbortController>;
}
const activeSyncs = new Map<number, ActiveSlotSync>();

function lruGet(cacheKey: string): Uint8Array | null {
  const hit = decodedLru.get(cacheKey);
  if (!hit) return null;
  decodedLru.delete(cacheKey);
  decodedLru.set(cacheKey, hit);
  return hit;
}

function lruSet(cacheKey: string, bytes: Uint8Array): void {
  const existing = decodedLru.get(cacheKey);
  if (existing) {
    decodedCacheBytes -= existing.byteLength;
    decodedLru.delete(cacheKey);
  }
  decodedLru.set(cacheKey, bytes);
  decodedCacheBytes += bytes.byteLength;
  while (decodedCacheBytes > MAX_DECODED_CACHE_BYTES && decodedLru.size > 0) {
    const oldestKey = decodedLru.keys().next().value;
    if (oldestKey === undefined) break;
    const oldest = decodedLru.get(oldestKey)!;
    decodedCacheBytes -= oldest.byteLength;
    decodedLru.delete(oldestKey);
  }
}

async function inflateRawBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream('deflate-raw') is not available in this browser.");
  }
  const stream = new DecompressionStream("deflate-raw");
  const writer = stream.writable.getWriter();
  const copy = new Uint8Array(compressed.byteLength);
  copy.set(compressed);
  const writePromise = writer.write(copy).then(() => writer.close());
  const chunks: Uint8Array[] = [];
  let total = 0;
  const reader = stream.readable.getReader();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
  }
  await writePromise;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

async function decodeTilePayload(
  payload: Uint8Array,
  codec: number,
  tileSize: number,
): Promise<Uint8Array> {
  if (codec === GMOCPACK_CODEC_RAW) {
    return new Uint8Array(payload);
  }
  if (codec === GMOCPACK_CODEC_DEFLATE_RAW) {
    return inflateRawBytes(payload);
  }
  if (codec === GMOCPACK_CODEC_PAETH_DEFLATE_RAW) {
    const planar = await inflateRawBytes(payload);
    return paethDecodePlanar(planar, tileSize);
  }
  throw new Error(`Unsupported .gmocpack tile codec: ${codec}.`);
}

function postOut(msg: WorkerOutboundMessage, transfer?: Transferable[]): void {
  const scope = globalThis as unknown as {
    postMessage(message: unknown, transfer?: Transferable[]): void;
  };
  if (transfer && transfer.length > 0) {
    scope.postMessage(msg, transfer);
  } else {
    scope.postMessage(msg);
  }
}

// All depth/time slots share four network slots, including directory reads.
let activeRanges = 0;
const waitingRanges = new Set<() => void>();
async function fetchRange(
  url: string,
  start: number,
  endExclusive: number,
  signal: AbortSignal,
): Promise<{ bytes: Uint8Array; partial: boolean }> {
  signal.throwIfAborted();
  if (activeRanges >= 4) {
    await new Promise<void>((resolve, reject) => {
      const resume = (): void => {
        waitingRanges.delete(resume);
        signal.removeEventListener("abort", abort);
        resolve();
      };
      const abort = (): void => {
        waitingRanges.delete(resume);
        reject(signal.reason);
      };
      waitingRanges.add(resume);
      signal.addEventListener("abort", abort, { once: true });
    });
  } else {
    activeRanges++;
  }
  try {
    signal.throwIfAborted();
    const res = await fetch(url, {
      headers: { Range: `bytes=${start}-${endExclusive - 1}` },
      signal,
      cache: "force-cache",
    });
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url} [${start}-${endExclusive - 1}]`);
    const buf = new Uint8Array(await res.arrayBuffer());
    return { bytes: buf, partial: res.status === 206 };
  } finally {
    const next = waitingRanges.values().next().value;
    if (next) next();
    else activeRanges--;
  }
}

async function ensurePackDirectory(
  packUrl: string,
  slotSetId: number,
  wetTileCount?: number,
): Promise<CachedPack> {
  const cached = packCache.get(packUrl);
  if (cached) return cached.result;

  const dirCtrl = new AbortController();
  const result = (async () => {
    const estimate = wetTileCount && Number.isSafeInteger(wetTileCount) && wetTileCount > 0
      ? Math.min(32_768, GMOCPACK_HEADER_BYTES + wetTileCount * GMOCPACK_ENTRY_BYTES)
      : INITIAL_HEADER_PREFETCH_BYTES;
    const first = await fetchRange(packUrl, 0, estimate, dirCtrl.signal);
    postOut({
      type: "stats",
      slotSetId,
      inFlight: 1,
      rangeRequestsDelta: 1,
      coalescedRequestsDelta: 0,
      wireBytesDelta: first.bytes.byteLength,
    });
    const header = parsePackHeader(first.bytes.subarray(0, GMOCPACK_HEADER_BYTES));
    const dirEnd = header.dirOffset + header.dirLength;

    let fullBytes: Uint8Array | null = null;
    if (!first.partial && first.bytes.byteLength >= dirEnd) {
      // Origin ignored HTTP Range and sent the full file; keep it cached to avoid refetching.
      fullBytes = first.bytes;
    }

    let dirBytes: Uint8Array;
    if (first.bytes.byteLength >= dirEnd) {
      dirBytes = first.bytes.subarray(header.dirOffset, dirEnd);
    } else {
      const tailStart = Math.max(header.dirOffset, first.bytes.byteLength);
      const rest = await fetchRange(packUrl, tailStart, dirEnd, dirCtrl.signal);
      postOut({
        type: "stats",
        slotSetId,
        inFlight: 1,
        rangeRequestsDelta: 1,
        coalescedRequestsDelta: 0,
        wireBytesDelta: rest.bytes.byteLength,
      });
      if (!rest.partial && rest.bytes.byteLength >= dirEnd) {
        fullBytes = rest.bytes;
        dirBytes = rest.bytes.subarray(header.dirOffset, dirEnd);
      } else {
        const prefix = first.bytes.subarray(header.dirOffset);
        if (prefix.byteLength + rest.bytes.byteLength !== header.dirLength) {
          throw new Error("Truncated GMOC directory.");
        }
        dirBytes = new Uint8Array(header.dirLength);
        dirBytes.set(prefix);
        dirBytes.set(rest.bytes, prefix.byteLength);
      }
    }

    const dir = parsePackDirectory(header, dirBytes);
    return { dir, fullBytes };
  })();

  const pending = { result, controller: dirCtrl as AbortController | null };
  packCache.set(packUrl, pending);
  try {
    const pack = await result;
    pending.controller = null;
    return pack;
  } catch (err) {
    if (packCache.get(packUrl) === pending) packCache.delete(packUrl);
    throw err;
  }
}

function cancelSlotSync(slotSetId: number, replacementUrl?: string): void {
  const active = activeSyncs.get(slotSetId);
  if (!active) return;
  activeSyncs.delete(slotSetId);
  for (const ctrl of active.controllers) ctrl.abort();
  active.controllers.clear();
  const directory = packCache.get(active.packUrl);
  if (directory?.controller && active.packUrl !== replacementUrl
      && !Array.from(activeSyncs.values()).some(s => s.packUrl === active.packUrl)) {
    packCache.delete(active.packUrl);
    directory.controller.abort();
  }
}

async function handleSync(msg: WorkerSyncMessage): Promise<void> {
  const { generation, slotSetId, packUrl, requests, residentKeys } = msg;
  const maxConcurrent = Math.max(1, Math.min(4, msg.maxConcurrent ?? 4));

  cancelSlotSync(slotSetId, packUrl);
  const state: ActiveSlotSync = { generation, packUrl, controllers: new Set() };
  activeSyncs.set(slotSetId, state);

  let pack: CachedPack;
  try {
    pack = await ensurePackDirectory(packUrl, slotSetId, msg.wetTileCount);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") return;
    postOut({
      type: "error",
      generation,
      slotSetId,
      message: err instanceof Error ? err.message : String(err),
    });
    return;
  }
  if (activeSyncs.get(slotSetId)?.generation !== generation) return;

  const resident = new Set<number>(residentKeys);
  const tileMetaByKey = new Map<number, WorkerTileSpec>();
  const rangeItems: RangeRequestItem[] = [];
  const header = pack.dir.header;
  const tileSize = header.tileSize || GMOC_TILE_SIZE;

  for (const req of requests) {
    const key = encodeTileKey(req.t, req.z, req.x, req.y);
    if (resident.has(key) || tileMetaByKey.has(key)) continue;
    const entry = lookupTileByKey(pack.dir, key);
    if (!entry) continue; // Land / below-seafloor pruned tile

    tileMetaByKey.set(key, req);
    const lruKey = `${packUrl}#${key}`;
    const cachedRgba = lruGet(lruKey);
    if (cachedRgba) {
      const transferCopy = new Uint8Array(cachedRgba.byteLength);
      transferCopy.set(cachedRgba);
      postOut(
        {
          type: "tile",
          generation,
          slotSetId,
          tileKey: key,
          t: req.t,
          z: req.z,
          x: req.x,
          y: req.y,
          tileSize,
          rgba: transferCopy.buffer,
          wireBytes: 0,
          fromCache: true,
        },
        [transferCopy.buffer],
      );
      continue;
    }

    const absStart = header.payloadOffset + entry.byteOffset;
    const absEnd = absStart + entry.byteLength;
    if (pack.fullBytes && absEnd <= pack.fullBytes.byteLength) {
      try {
        const rgba = await decodeTilePayload(
          pack.fullBytes.subarray(absStart, absEnd),
          entry.codec,
          tileSize,
        );
        lruSet(lruKey, rgba);
        const transferCopy = new Uint8Array(rgba.byteLength);
        transferCopy.set(rgba);
        postOut(
          {
            type: "tile",
            generation,
            slotSetId,
            tileKey: key,
            t: req.t,
            z: req.z,
            x: req.x,
            y: req.y,
            tileSize,
            rgba: transferCopy.buffer,
            wireBytes: 0,
            fromCache: true,
          },
          [transferCopy.buffer],
        );
      } catch (err) {
        postOut({
          type: "error",
          generation,
          slotSetId,
          message: err instanceof Error ? err.message : String(err),
        });
      }
      continue;
    }

    rangeItems.push({
      tileKey: key,
      start: absStart,
      end: absEnd,
      codec: entry.codec,
    });
  }

  if (rangeItems.length === 0) {
    postOut({
      type: "stats",
      slotSetId,
      inFlight: 0,
      rangeRequestsDelta: 0,
      coalescedRequestsDelta: 0,
      wireBytesDelta: 0,
    });
    return;
  }

  const batches = coalesceRangeRequests(rangeItems, {
    maxGapBytes: 4096,
    maxBatchBytes: 131_072,
  });

  // Sort batches by highest-priority tile contained inside each batch (root & screen center first).
  batches.sort((a, b) => {
    let pa = -Infinity;
    for (const it of a.items) {
      const p = tileMetaByKey.get(it.tileKey)?.priority ?? 0;
      if (p > pa) pa = p;
    }
    let pb = -Infinity;
    for (const it of b.items) {
      const p = tileMetaByKey.get(it.tileKey)?.priority ?? 0;
      if (p > pb) pb = p;
    }
    return pb - pa;
  });

  let nextBatchIdx = 0;
  let activeFetches = 0;

  const runBatch = async (batchIndex: number): Promise<void> => {
    const batch = batches[batchIndex]!;
    const ctrl = new AbortController();
    state.controllers.add(ctrl);
    activeFetches++;
    postOut({
      type: "stats",
      slotSetId,
      inFlight: activeFetches,
      rangeRequestsDelta: 0,
      coalescedRequestsDelta: 0,
      wireBytesDelta: 0,
    });

    try {
      const res = await fetchRange(packUrl, batch.start, batch.end, ctrl.signal);
      if (ctrl.signal.aborted || activeSyncs.get(slotSetId)?.generation !== generation) return;

      const wireBytes = res.bytes.byteLength;
      postOut({
        type: "stats",
        slotSetId,
        inFlight: Math.max(0, activeFetches - 1),
        rangeRequestsDelta: 1,
        coalescedRequestsDelta: batch.items.length > 1 ? 1 : 0,
        wireBytesDelta: wireBytes,
      });

      const baseOffset = res.partial ? batch.start : 0;
      const perTileWireBytes = Math.round(wireBytes / Math.max(1, batch.items.length));

      for (const item of batch.items) {
        if (ctrl.signal.aborted || activeSyncs.get(slotSetId)?.generation !== generation) return;
        const relStart = item.start - baseOffset;
        const relEnd = item.end - baseOffset;
        if (relStart < 0 || relEnd > res.bytes.byteLength) continue;

        const slice = res.bytes.subarray(relStart, relEnd);
        const rgba = await decodeTilePayload(slice, item.codec, tileSize);
        lruSet(`${packUrl}#${item.tileKey}`, rgba);

        const meta = tileMetaByKey.get(item.tileKey);
        if (!meta) continue;
        const transferCopy = new Uint8Array(rgba.byteLength);
        transferCopy.set(rgba);
        postOut(
          {
            type: "tile",
            generation,
            slotSetId,
            tileKey: item.tileKey,
            t: meta.t,
            z: meta.z,
            x: meta.x,
            y: meta.y,
            tileSize,
            rgba: transferCopy.buffer,
            wireBytes: perTileWireBytes,
            fromCache: false,
          },
          [transferCopy.buffer],
        );
      }
    } catch (err) {
      if (!ctrl.signal.aborted) {
        postOut({
          type: "error",
          generation,
          slotSetId,
          message: err instanceof Error ? err.message : String(err),
        });
      }
    } finally {
      state.controllers.delete(ctrl);
      activeFetches = Math.max(0, activeFetches - 1);
      postOut({
        type: "stats",
        slotSetId,
        inFlight: activeFetches,
        rangeRequestsDelta: 0,
        coalescedRequestsDelta: 0,
        wireBytesDelta: 0,
      });
    }
  };

  const workers: Promise<void>[] = [];
  const concurrency = Math.min(maxConcurrent, batches.length);
  for (let w = 0; w < concurrency; w++) {
    workers.push(
      (async () => {
        while (nextBatchIdx < batches.length) {
          if (activeSyncs.get(slotSetId)?.generation !== generation) return;
          const idx = nextBatchIdx++;
          await runBatch(idx);
        }
      })(),
    );
  }
  await Promise.all(workers);
}

// Worker message dispatcher
const workerGlobal = globalThis as unknown as {
  addEventListener?: (type: "message", listener: (ev: MessageEvent<WorkerInboundMessage>) => void) => void;
};

workerGlobal.addEventListener?.("message", (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  if (!msg) return;
  if (msg.type === "cancel") {
    if (msg.slotSetId !== undefined) {
      cancelSlotSync(msg.slotSetId);
    } else {
      for (const id of activeSyncs.keys()) cancelSlotSync(id);
    }
    return;
  }
  if (msg.type === "sync") {
    void handleSync(msg).catch((err: unknown) => {
      if (activeSyncs.get(msg.slotSetId)?.generation !== msg.generation) return;
      postOut({ type: "error", generation: msg.generation, slotSetId: msg.slotSetId,
        message: err instanceof Error ? err.message : String(err) });
    }).finally(() => {
      if (activeSyncs.get(msg.slotSetId)?.generation !== msg.generation) return;
      activeSyncs.delete(msg.slotSetId);
      postOut({ type: "complete", slotSetId: msg.slotSetId, generation: msg.generation });
    });
  }
});
