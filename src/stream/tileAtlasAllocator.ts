/**
 * Fixed-memory GPU Tile Atlas LRU slot allocator & 2 KB Page Table indirection generator.
 *
 * Desktop tier: 1024 x 1024 RGBA8 atlas = 16 x 16 = 256 tile slots of 64 x 64 (4 MB VRAM).
 * Mobile tier:   512 x 512  RGBA8 atlas =  8 x  8 =  64 tile slots of 64 x 64 (1 MB VRAM).
 *
 * Page Table Texture:
 *   width = 2 << pageTableZoom (32 for z=4, 16 for z=3)
 *   height = 1 << pageTableZoom (16 for z=4, 8 for z=3)
 *   RGBA8 texel (cx, cy):
 *     R = atlasSlotX (0..slotsPerSide-1)
 *     G = atlasSlotY (0..slotsPerSide-1)
 *     B = residentZoom (0..pageTableZoom)
 *     A = valid (255 = ready, 0 = uninitialized)
 */

import { GMOC_TILE_SIZE, tilesXForZoom, tilesYForZoom } from "../format/morton.js";

export interface AtlasSlotInfo {
  readonly slotIndex: number;
  readonly slotX: number;
  readonly slotY: number;
  readonly pixelX: number;
  readonly pixelY: number;
  readonly tileKey: number;
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly pinned: boolean;
  lastTouchedFrame: number;
}

export interface TileAtlasAllocatorOptions {
  /** Number of 64x64 slots along each axis (16 for desktop 1024x1024, 8 for mobile 512x512). */
  readonly slotsPerSide?: number;
  /** Tile size in texels (default 64). */
  readonly tileSize?: number;
  /** Finest quadtree zoom represented by the page table (default 4 -> 32x16 = 2 KB). */
  readonly pageTableZoom?: number;
}

export class TileAtlasAllocator {
  readonly slotsPerSide: number;
  readonly capacity: number;
  readonly tileSize: number;
  readonly atlasSize: number;
  readonly pageTableZoom: number;
  readonly pageTableWidth: number;
  readonly pageTableHeight: number;
  readonly pageTableBytes: Uint8Array;

  private readonly slots: (AtlasSlotInfo | null)[];
  private readonly keyToSlot = new Map<number, number>();
  private frameCounter = 0;
  private pageTableDirty = true;

  constructor(options: TileAtlasAllocatorOptions = {}) {
    this.slotsPerSide = options.slotsPerSide ?? 16;
    this.capacity = this.slotsPerSide * this.slotsPerSide;
    this.tileSize = options.tileSize ?? GMOC_TILE_SIZE;
    this.atlasSize = this.slotsPerSide * this.tileSize;
    this.pageTableZoom = options.pageTableZoom ?? 4;
    this.pageTableWidth = tilesXForZoom(this.pageTableZoom);
    this.pageTableHeight = tilesYForZoom(this.pageTableZoom);
    this.pageTableBytes = new Uint8Array(this.pageTableWidth * this.pageTableHeight * 4);
    this.slots = new Array<AtlasSlotInfo | null>(this.capacity).fill(null);
  }

  get residentCount(): number {
    return this.keyToSlot.size;
  }

  get isPageTableDirty(): boolean {
    return this.pageTableDirty;
  }

  beginFrame(): void {
    this.frameCounter++;
  }

  has(tileKey: number): boolean {
    return this.keyToSlot.has(tileKey >>> 0);
  }

  get(tileKey: number): AtlasSlotInfo | null {
    const idx = this.keyToSlot.get(tileKey >>> 0);
    if (idx === undefined) return null;
    const slot = this.slots[idx]!;
    slot.lastTouchedFrame = this.frameCounter;
    return slot;
  }

  touch(tileKey: number): boolean {
    const idx = this.keyToSlot.get(tileKey >>> 0);
    if (idx === undefined) return false;
    this.slots[idx]!.lastTouchedFrame = this.frameCounter;
    return true;
  }

  /**
   * Allocate or reuse a slot for `(tileKey, z, x, y)`.
   * Evicts the least-recently-used non-pinned slot if full.
   * Returns null only if every slot is pinned.
   */
  allocate(
    tileKey: number,
    z: number,
    x: number,
    y: number,
    pinned = z === 0,
  ): { slot: AtlasSlotInfo; evictedTileKey: number | null } | null {
    const key = tileKey >>> 0;
    const existingIdx = this.keyToSlot.get(key);
    if (existingIdx !== undefined) {
      const existing = this.slots[existingIdx]!;
      existing.lastTouchedFrame = this.frameCounter;
      return { slot: existing, evictedTileKey: null };
    }

    // 1. Find a free slot.
    let targetIdx = -1;
    for (let i = 0; i < this.capacity; i++) {
      if (this.slots[i] === null) {
        targetIdx = i;
        break;
      }
    }

    // 2. Evict least-recently-used non-pinned slot.
    let evictedTileKey: number | null = null;
    if (targetIdx < 0) {
      let oldestFrame = Infinity;
      for (let i = 0; i < this.capacity; i++) {
        const candidate = this.slots[i];
        if (!candidate || candidate.pinned) continue;
        if (candidate.lastTouchedFrame < oldestFrame) {
          oldestFrame = candidate.lastTouchedFrame;
          targetIdx = i;
        }
      }
      if (targetIdx < 0) return null;
      evictedTileKey = this.slots[targetIdx]!.tileKey;
      this.keyToSlot.delete(evictedTileKey);
    }

    const slotX = targetIdx % this.slotsPerSide;
    const slotY = Math.floor(targetIdx / this.slotsPerSide);
    const slot: AtlasSlotInfo = {
      slotIndex: targetIdx,
      slotX,
      slotY,
      pixelX: slotX * this.tileSize,
      pixelY: slotY * this.tileSize,
      tileKey: key,
      z,
      x,
      y,
      pinned,
      lastTouchedFrame: this.frameCounter,
    };
    this.slots[targetIdx] = slot;
    this.keyToSlot.set(key, targetIdx);
    this.pageTableDirty = true;
    return { slot, evictedTileKey };
  }

  /** Clear all resident slots (e.g. when switching depth slab or timestep). */
  clear(): void {
    this.slots.fill(null);
    this.keyToSlot.clear();
    this.pageTableBytes.fill(0);
    this.pageTableDirty = true;
  }

  /**
   * Rebuild the compact 2 KB RGBA8 indirection page table covering the entire globe.
   * Coarser tiles are painted first, then finer resident tiles overwrite their sub-rectangles,
   * guaranteeing every cell points to the finest currently-resident tile covering it.
   */
  rebuildPageTable(): Uint8Array {
    this.pageTableBytes.fill(0);
    const resident: AtlasSlotInfo[] = [];
    for (let i = 0; i < this.capacity; i++) {
      const slot = this.slots[i];
      if (slot) resident.push(slot);
    }
    // Paint coarser zoom levels first so finer tiles override them.
    resident.sort((a, b) => a.z - b.z);

    const w = this.pageTableWidth;
    const h = this.pageTableHeight;
    const maxZ = this.pageTableZoom;

    for (const slot of resident) {
      const z = Math.min(slot.z, maxZ);
      const span = 1 << (maxZ - z);
      const startX = slot.x * span;
      const startY = slot.y * span;
      const endX = Math.min(w, startX + span);
      const endY = Math.min(h, startY + span);
      for (let cy = startY; cy < endY; cy++) {
        for (let cx = startX; cx < endX; cx++) {
          const off = (cy * w + cx) * 4;
          this.pageTableBytes[off] = slot.slotX;
          this.pageTableBytes[off + 1] = slot.slotY;
          this.pageTableBytes[off + 2] = z;
          this.pageTableBytes[off + 3] = 255;
        }
      }
    }
    this.pageTableDirty = false;
    return this.pageTableBytes;
  }
}
