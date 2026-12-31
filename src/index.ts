/**
 * `@foss-earth/gmoc` pure entry point.
 * Contains types, constants, quantization math, Morton/quadtree math,
 * `.gmocpack` v1 binary header/directory parser, manifest validator, and curated presets.
 *
 * Strictly zero DOM, zero Babylon.js, and zero Node dependencies.
 */

export {
  GMOC_MAX_SUPPORTED_ZOOM,
  GMOC_TILE_APRON,
  GMOC_TILE_INTERIOR,
  GMOC_TILE_SIZE,
  apronSlotUV,
  apronTexelLonLat,
  comparePayloadOrder,
  decodeMorton2D,
  decodeTileKey,
  encodeTileKey,
  morton2D,
  tileGeoBounds,
  tilesXForZoom,
  tilesYForZoom,
  wrapLonDeg,
  wrapLonRad,
  type TileCoord,
  type TileGeoBounds,
  type TileKeyParts,
} from "./format/morton.js";

export {
  decodeSalinity,
  decodeTemperature,
  decodeVelocity,
  encodeSalinityWet,
  encodeTemperature,
  encodeVelocity,
  paethDecodePlanar,
  paethEncodePlanar,
  paethPredictor,
  readQuantizedTexel,
  sampleTileBilinear,
  writeQuantizedTexel,
  type DecodedOceanSample,
  type QuantizationParams,
} from "./format/quantize.js";

export {
  DEFAULT_GMOC_DEPTHS_METERS,
  GMOC_MANIFEST_VERSION,
  GMOC_SHALLOW_DEEP_BOUNDARY_M,
  defaultGmocState,
  resolveNearestDepthSlab,
  validateGmocManifest,
  type GmocBackendKind,
  type GmocColorBy,
  type GmocDensityTier,
  type GmocDepthMode,
  type GmocDepthSlabManifest,
  type GmocManifest,
  type GmocRange2,
  type GmocSpeedPreset,
  type GmocState,
  type GmocTelemetry,
} from "./format/manifest.js";

export {
  GMOCPACK_CODEC_DEFLATE_RAW,
  GMOCPACK_CODEC_PAETH_DEFLATE_RAW,
  GMOCPACK_CODEC_RAW,
  GMOCPACK_ENTRY_BYTES,
  GMOCPACK_FLAG_DEFLATE_RAW,
  GMOCPACK_FLAG_PAETH,
  GMOCPACK_HEADER_BYTES,
  GMOCPACK_MAGIC,
  GMOCPACK_VERSION,
  buildPackBinary,
  coalesceRangeRequests,
  lookupTile,
  lookupTileByKey,
  packEntryFlags,
  parsePackDirectory,
  parsePackHeader,
  writePackHeader,
  type CoalesceOptions,
  type CoalescedRangeBatch,
  type GmocPackDirectory,
  type GmocPackEntry,
  type GmocPackHeader,
  type PackBuildInput,
  type PackTileRecordInput,
  type RangeRequestItem,
} from "./format/packReader.js";

export {
  GMOC_PRESETS,
  type GmocCameraTarget,
  type GmocPreset,
} from "./panel/presets.js";

export {
  GMOC_PARAMETERS,
  GMOC_SECTION_TITLES,
  GMOC_SETTING_IDS,
  GMOC_TAB,
} from "./settings.js";
