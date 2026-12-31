import { describe, expect, it } from "vitest";
import { encodeTileKey, tileGeoBounds } from "../src/index.js";
import { planFrustumTiles } from "../src/stream/frustumPlanner.js";
import { TileAtlasAllocator } from "../src/stream/tileAtlasAllocator.js";

const EARTH_R = 6_378_137;

function nadirCameraAt(latDeg: number, lonDeg: number, altitudeMeters: number, angularVelocityRadPerSec = 0) {
  const lat = (latDeg * Math.PI) / 180;
  const lon = (lonDeg * Math.PI) / 180;
  const ux = Math.cos(lat) * Math.cos(lon);
  const uy = Math.cos(lat) * Math.sin(lon);
  const uz = Math.sin(lat);
  const r = EARTH_R + altitudeMeters;
  return {
    eyeEcef: { x: ux * r, y: uy * r, z: uz * r },
    forwardEcef: { x: -ux, y: -uy, z: -uz },
    fovYRad: (50 * Math.PI) / 180,
    viewportWidthCss: 1280,
    viewportHeightCss: 720,
    angularVelocityRadPerSec,
  };
}

describe("Frustum-only JIT tile planner", () => {
  it("pins z = 0 root tiles on orbital view without over-fetching z = 3", () => {
    const plan = planFrustumTiles(nadirCameraAt(10, -35, 16_000_000), {
      maxZoom: 3,
      activeTimesteps: [0, 1],
    });
    const roots = plan.requests.filter(r => r.z === 0 && r.t === 0);
    expect(roots).toHaveLength(2);
    expect(roots.every(r => r.pinned)).toBe(true);
    expect(plan.maxSelectedZoom).toBeLessThanOrEqual(1);
  });

  it("zooming onto the Gulf Stream selects Atlantic LOD 2-3 tiles and ZERO Pacific LOD 2-3 tiles", () => {
    const plan = planFrustumTiles(nadirCameraAt(37.5, -66.5, 1_800_000), {
      maxZoom: 3,
      activeTimesteps: [0],
    });
    const fine = plan.visibleTiles.filter(t => t.z >= 2);
    expect(fine.length).toBeGreaterThan(0);
    expect(plan.maxSelectedZoom).toBeGreaterThanOrEqual(2);

    // Every LOD 2-3 tile must stay in the Atlantic/Americas hemisphere, NOT the open Pacific (+120..+180 or -180..-120)
    for (const tile of fine) {
      const b = tileGeoBounds(tile.z, tile.x, tile.y);
      const inFarPacific = b.lonCenterDeg > 110 || b.lonCenterDeg < -120;
      expect(inFarPacific).toBe(false);
    }
  });

  it("uses viewProjectionRTE to cull off-viewport tiles excluded by perspective frustum", () => {
    // Gulf Stream camera looking nadir at (37.5N, 66.5W), 2.3 Mm altitude, with a narrow perspective matrix.
    const cam = nadirCameraAt(37.5, -66.5, 2_300_000);
    const fx = cam.forwardEcef.x, fy = cam.forwardEcef.y, fz = cam.forwardEcef.z;
    // Build an orthonormal camera basis (right = normalize(forward x north), up = right x forward)
    let rx = fy * 1 - fz * 0, ry = fz * 0 - fx * 1, rz = fx * 0 - fy * 0;
    const rLen = Math.hypot(rx, ry, rz);
    rx /= rLen; ry /= rLen; rz /= rLen;
    const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    const aspect = cam.viewportWidthCss / cam.viewportHeightCss;
    const fScale = 1 / Math.tan(cam.fovYRad * 0.5);
    const xScale = fScale / aspect;
    // Babylon row-vector clip transform: v * M -> [dot(v,right)*xScale, dot(v,up)*fScale, 0, dot(v,fwd)]
    const viewProjectionRTE = [
      rx * xScale, ux * fScale, 0, fx,
      ry * xScale, uy * fScale, 0, fy,
      rz * xScale, uz * fScale, 0, fz,
      0, 0, 0, 0,
    ];
    const plan = planFrustumTiles({ ...cam, viewProjectionRTE }, {
      maxZoom: 3,
      activeTimesteps: [0],
    });
    const fine = plan.visibleTiles.filter(t => t.z >= 2);
    expect(fine.length).toBeGreaterThan(0);
    for (const tile of fine) {
      const b = tileGeoBounds(tile.z, tile.x, tile.y);
      expect(b.lonCenterDeg > 110 || b.lonCenterDeg < -120).toBe(false);
    }
    // Narrow perspective frustum must select strictly fewer or equal tiles than the enclosing diagonal cone.
    const conePlan = planFrustumTiles(cam, { maxZoom: 3, activeTimesteps: [0] });
    expect(fine.length).toBeLessThanOrEqual(conePlan.visibleTiles.filter(t => t.z >= 2).length);
  });

  it("holds back non-root requests during rapid camera slewing (fast-turn T5)", () => {
    const plan = planFrustumTiles(nadirCameraAt(37.5, -66.5, 1_800_000, 2.5), {
      maxZoom: 3,
      activeTimesteps: [0],
    });
    expect(plan.heldBackByFastTurn).toBe(true);
    expect(plan.requests.every(r => r.z === 0)).toBe(true);
  });
});

describe("TileAtlasAllocator LRU & 2 KB Page Table", () => {
  it("preserves pinned z = 0 slots on LRU eviction and builds finest-resident page table", () => {
    const alloc = new TileAtlasAllocator({ slotsPerSide: 2, pageTableZoom: 3 }); // 4 slots total, 16x8 page table
    expect(alloc.pageTableWidth).toBe(16);
    expect(alloc.pageTableHeight).toBe(8);
    expect(alloc.pageTableBytes.byteLength).toBe(16 * 8 * 4);

    alloc.beginFrame();
    const r0 = alloc.allocate(encodeTileKey(0, 0, 0, 0), 0, 0, 0, true)!;
    const r1 = alloc.allocate(encodeTileKey(0, 0, 1, 0), 0, 1, 0, true)!;
    alloc.beginFrame();
    const f1 = alloc.allocate(encodeTileKey(0, 2, 1, 1), 2, 1, 1, false)!;
    alloc.beginFrame();
    const f2 = alloc.allocate(encodeTileKey(0, 2, 2, 1), 2, 2, 1, false)!;
    alloc.beginFrame();
    // 5th allocation must evict f1 (oldest non-pinned), never pinned r0/r1
    const f3 = alloc.allocate(encodeTileKey(0, 3, 4, 2), 3, 4, 2, false)!;

    expect(f3.evictedTileKey).toBe(f1.slot.tileKey);
    expect(alloc.has(r0.slot.tileKey)).toBe(true);
    expect(alloc.has(r1.slot.tileKey)).toBe(true);
    expect(alloc.has(f2.slot.tileKey)).toBe(true);

    const pt = alloc.rebuildPageTable();
    // Cell (4, 2) at z = 3 must point directly to f3 (z = 3)
    const fineOff = (2 * 16 + 4) * 4;
    expect(pt[fineOff]).toBe(f3.slot.slotX);
    expect(pt[fineOff + 1]).toBe(f3.slot.slotY);
    expect(pt[fineOff + 2]).toBe(3);
    expect(pt[fineOff + 3]).toBe(255);

    // Cell (0, 0) has no fine tile -> falls back smoothly to pinned root r0 (z = 0)
    expect(pt[0]).toBe(r0.slot.slotX);
    expect(pt[1]).toBe(r0.slot.slotY);
    expect(pt[2]).toBe(0);
    expect(pt[3]).toBe(255);
  });
});
