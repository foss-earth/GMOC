import { readFileSync } from "node:fs";
import { afterEach, expect, it, vi } from "vitest";
import type { WorkerInboundMessage, WorkerOutboundMessage } from "../src/stream/decode.worker.js";
import { createGmocStreamClient } from "../src/stream/streamClient.js";

const origin = "https://example.org/data/";
const data = new URL("../public/data/", import.meta.url);
const manifest = readFileSync(new URL("manifest.json", data), "utf8");
const view = {
  camera: {
    eyeEcef: { x: 21_000_000, y: 0, z: 0 },
    forwardEcef: { x: -1, y: 0, z: 0 },
    fovYRad: 0.9, viewportWidthCss: 1280, viewportHeightCss: 720,
  },
  shallowDepthMeters: 5, deepDepthMeters: 1500, dualDepth: true, timeIndexFloat: 0,
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

/** Run the actual worker protocol against byte ranges from the shipped archives. */
async function setup(source = manifest) {
  let receive: (event: MessageEvent<WorkerInboundMessage>) => void;
  let deliver: (event: MessageEvent<WorkerOutboundMessage>) => void;
  const requests: { file: string; start: number; end: number }[] = [];
  const inbound: WorkerInboundMessage[] = [];
  const outbound: WorkerOutboundMessage[] = [];
  const packs = new Map<string, Buffer>();
  let active = 0, peak = 0;
  vi.stubGlobal("addEventListener", (_: string, listener: typeof receive) => { receive = listener; });
  vi.stubGlobal("postMessage", (message: WorkerOutboundMessage) => {
    outbound.push(message);
    deliver(new MessageEvent("message", { data: message }));
  });
  vi.stubGlobal("fetch", async (url: string, options: RequestInit) => {
    const file = new URL(url).pathname.split("/").at(-1)!;
    const range = new Headers(options.headers).get("Range")!;
    const [start, end] = range.slice(6).split("-").map(Number);
    requests.push({ file, start, end });
    active++;
    peak = Math.max(active, peak);
    await new Promise(resolve => setTimeout(resolve, 5));
    active--;
    options.signal?.throwIfAborted();
    if (!packs.has(file)) packs.set(file, readFileSync(new URL(file, data)));
    return new Response(new Uint8Array(packs.get(file)!.subarray(start, end + 1)), { status: 206 });
  });
  await import("../src/stream/decode.worker.js");
  const first = vi.fn();
  const client = createGmocStreamClient({
    fetchFn: async () => new Response(source),
    createWorker: () => ({
      addEventListener(event: string, listener: typeof deliver) {
        if (event === "message") deliver = listener;
      },
      postMessage(message: WorkerInboundMessage) {
        inbound.push(message);
        receive(new MessageEvent("message", { data: message }));
      },
      terminate() {},
    }) as unknown as Worker,
    sink: { uploadAtlasTile: vi.fn(), uploadPageTable: vi.fn() },
    onInitialCoverage: first,
  });
  await client.loadManifest(origin + "manifest.json");
  return { client, first, requests, inbound, outbound, peak: () => peak };
}

it("delivers two roots below 60 KB before refining and shares four fetches across all slots", async () => {
  const { client, first, requests, inbound, outbound, peak } = await setup();
  for (let i = 0; i < 10; i++) client.syncView(view);
  expect(inbound).toHaveLength(1);
  await vi.waitFor(() => expect(first).toHaveBeenCalledOnce());
  expect(client.getStats()).toMatchObject({ residentTiles: 2, currentZoomMax: 0, lastError: null });
  expect(client.getStats().streamedBytes).toBeLessThan(60_000);
  expect(requests.every(req => req.file.includes("0005m"))).toBe(true);
  expect(requests[0].end + 1).toBe(requests[1].start);
  client.syncView(view);
  await vi.waitFor(() => expect(outbound.filter(m => m.type === "complete")).toHaveLength(
    inbound.filter(m => m.type === "sync").length,
  ));
  expect(client.getStats().residentTiles).toBeGreaterThanOrEqual(8);
  expect(client.getStats().lastError).toBeNull();
  expect(peak()).toBeLessThanOrEqual(4);
  const count = inbound.length;
  client.syncView(view);
  expect(inbound).toHaveLength(count);
  client.dispose();
});

it("fetches just the missing directory tail without a count hint", async () => {
  const { client, first, requests } = await setup(JSON.stringify(JSON.parse(manifest), (key, value) =>
    key === "wetTileCount" ? undefined : value,
  ));
  client.syncView(view);
  await vi.waitFor(() => expect(first).toHaveBeenCalledOnce());
  expect(requests[0].start).toBe(0);
  for (let i = 1; i < requests.length; i++) expect(requests[i].start).toBe(requests[i - 1].end + 1);
  expect(client.getStats().streamedBytes).toBeLessThan(60_000);
  client.dispose();
});

it("cancels an in-flight directory on disable and resumes without stale uploads", async () => {
  const { client, first, outbound } = await setup();
  client.syncView(view);
  client.suspend();
  client.syncView({ ...view, shallowDepthMeters: 100 });
  await vi.waitFor(() => expect(first).toHaveBeenCalledOnce());
  expect(outbound.filter(m => m.type === "tile")).toHaveLength(2);
  expect(client.getStats().lastError).toBeNull();
  client.dispose();
});
