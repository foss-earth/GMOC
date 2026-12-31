/**
 * Fixed-memory GPU Tile Atlas (1024x1024 desktop / 512x512 mobile) + 2 KB Page Table
 * texture resources shared by WebGPU, WebGL2, and ScalarOverlay renderers.
 *
 * Strictly imports specific `@babylonjs/core/...` submodules (no barrel imports).
 */

import { Constants } from "@babylonjs/core/Engines/constants.js";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine.js";
import "@babylonjs/core/Engines/Extensions/engine.rawTexture.js";
import "@babylonjs/core/Engines/WebGPU/Extensions/engine.rawTexture.js";
import { RawTexture } from "@babylonjs/core/Materials/Textures/rawTexture.js";
import { Texture } from "@babylonjs/core/Materials/Textures/texture.js";
import type { InternalTexture } from "@babylonjs/core/Materials/Textures/internalTexture.js";
import type { Scene } from "@babylonjs/core/scene.js";
import { GMOC_TILE_SIZE } from "../format/morton.js";
import type { GmocSlotSetId } from "../stream/streamClient.js";

export interface GmocAtlasSlotTextures {
  readonly atlas: RawTexture;
  readonly pageTable: RawTexture;
}

export interface GmocAtlasGpuResources {
  readonly slotsPerSide: number;
  readonly atlasSize: number;
  readonly pageTableWidth: number;
  readonly pageTableHeight: number;
  getSlot(id: GmocSlotSetId): GmocAtlasSlotTextures;
  uploadAtlasTile(
    id: GmocSlotSetId,
    pixelX: number,
    pixelY: number,
    tileSize: number,
    rgba: Uint8Array,
  ): void;
  uploadPageTable(id: GmocSlotSetId, width: number, height: number, bytes: Uint8Array): void;
  dispose(): void;
}

type EngineWithSubRegionUpdate = AbstractEngine & {
  updateTextureData?: (
    texture: InternalTexture,
    buffer: ArrayBufferView,
    x: number,
    y: number,
    width: number,
    height: number,
    faceIndex?: number,
    lod?: number,
    generateMipMaps?: boolean,
  ) => void;
  updateRawTexture?: (
    texture: InternalTexture | null,
    data: ArrayBufferView | null,
    format: number,
    invertY: boolean,
    compression?: string | null,
    type?: number,
    useSRGBBuffer?: boolean,
  ) => void;
  _device?: GPUDevice;
  _gl?: WebGL2RenderingContext | WebGLRenderingContext;
};

const SLOT_NAMES: readonly string[] = ["shallow-t0", "shallow-t1", "deep-t0", "deep-t1"];

function uploadSubRegion(
  engine: EngineWithSubRegionUpdate,
  texture: RawTexture,
  rgba: Uint8Array,
  pixelX: number,
  pixelY: number,
  width: number,
  height: number,
): void {
  const internal = texture.getInternalTexture();
  if (!internal) return;

  // On WebGPU, queue.writeTexture directly avoids per-tile mappedAtCreation staging buffers.
  if (engine.isWebGPU && engine._device) {
    const hw = internal._hardwareTexture as { underlyingResource?: GPUTexture } | null;
    if (hw?.underlyingResource) {
      engine._device.queue.writeTexture(
        { texture: hw.underlyingResource, origin: { x: pixelX, y: pixelY, z: 0 } },
        rgba.buffer as ArrayBuffer,
        { offset: rgba.byteOffset, bytesPerRow: width * 4, rowsPerImage: height },
        { width, height, depthOrArrayLayers: 1 },
      );
      return;
    }
  }

  if (typeof engine.updateTextureData === "function") {
    engine.updateTextureData(internal, rgba, pixelX, pixelY, width, height, 0, 0, false);
    return;
  }

  // Fallback for WebGL contexts
  if (engine._gl) {
    const gl = engine._gl;
    const hw = internal._hardwareTexture as { underlyingResource?: WebGLTexture } | null;
    if (hw?.underlyingResource) {
      gl.bindTexture(gl.TEXTURE_2D, hw.underlyingResource);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, pixelX, pixelY, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    }
  }
}

export function createGmocAtlasResources(
  scene: Scene,
  options: { readonly slotsPerSide?: number; readonly pageTableWidth?: number; readonly pageTableHeight?: number } = {},
): GmocAtlasGpuResources {
  const engine = scene.getEngine() as EngineWithSubRegionUpdate;
  const slotsPerSide = options.slotsPerSide ?? 16;
  const atlasSize = slotsPerSide * GMOC_TILE_SIZE;
  const pageTableWidth = options.pageTableWidth ?? 32;
  const pageTableHeight = options.pageTableHeight ?? 16;

  const zeroAtlas = new Uint8Array(atlasSize * atlasSize * 4);
  const zeroPageTable = new Uint8Array(pageTableWidth * pageTableHeight * 4);

  const slots: GmocAtlasSlotTextures[] = ([0, 1, 2, 3] as GmocSlotSetId[]).map(id => {
    const label = SLOT_NAMES[id]!;
    const atlas = new RawTexture(
      zeroAtlas,
      atlasSize,
      atlasSize,
      Constants.TEXTUREFORMAT_RGBA,
      scene,
      false,
      false,
      Texture.BILINEAR_SAMPLINGMODE,
      Constants.TEXTURETYPE_UNSIGNED_BYTE,
    );
    atlas.name = `gmoc-atlas-${label}`;
    atlas.wrapU = Texture.CLAMP_ADDRESSMODE;
    atlas.wrapV = Texture.CLAMP_ADDRESSMODE;

    const pageTable = new RawTexture(
      zeroPageTable,
      pageTableWidth,
      pageTableHeight,
      Constants.TEXTUREFORMAT_RGBA,
      scene,
      false,
      false,
      Texture.NEAREST_SAMPLINGMODE,
      Constants.TEXTURETYPE_UNSIGNED_BYTE,
    );
    pageTable.name = `gmoc-pagetable-${label}`;
    pageTable.wrapU = Texture.CLAMP_ADDRESSMODE;
    pageTable.wrapV = Texture.CLAMP_ADDRESSMODE;

    return { atlas, pageTable };
  });

  let disposed = false;

  return {
    slotsPerSide,
    atlasSize,
    pageTableWidth,
    pageTableHeight,

    getSlot(id: GmocSlotSetId): GmocAtlasSlotTextures {
      return slots[id]!;
    },

    uploadAtlasTile(
      id: GmocSlotSetId,
      pixelX: number,
      pixelY: number,
      tileSize: number,
      rgba: Uint8Array,
    ): void {
      if (disposed) return;
      uploadSubRegion(engine, slots[id]!.atlas, rgba, pixelX, pixelY, tileSize, tileSize);
    },

    uploadPageTable(id: GmocSlotSetId, width: number, height: number, bytes: Uint8Array): void {
      if (disposed) return;
      const pt = slots[id]!.pageTable;
      if (engine.isWebGPU && engine._device) {
        uploadSubRegion(engine, pt, bytes, 0, 0, width, height);
        return;
      }
      const internal = pt.getInternalTexture();
      if (internal && typeof engine.updateRawTexture === "function") {
        engine.updateRawTexture(
          internal,
          bytes,
          Constants.TEXTUREFORMAT_RGBA,
          false,
          null,
          Constants.TEXTURETYPE_UNSIGNED_BYTE,
          false,
        );
      } else {
        uploadSubRegion(engine, pt, bytes, 0, 0, width, height);
      }
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      for (const s of slots) {
        s.atlas.dispose();
        s.pageTable.dispose();
      }
    },
  };
}
