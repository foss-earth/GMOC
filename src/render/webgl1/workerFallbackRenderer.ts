/**
 * WebGL1 CPU-advected ribbon mesh fallback (`<= 3,072` particles x `8` segments).
 * Runs the same spherical RK2 integrator over decoded tile buffers and updates
 * one shared dynamic Babylon `Mesh` with a lightweight GLSL1 ShaderMaterial.
 */

import { VertexBuffer } from "@babylonjs/core/Buffers/buffer.js";
import { Constants } from "@babylonjs/core/Engines/constants.js";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore.js";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial.js";
import { Vector4, type Matrix } from "@babylonjs/core/Maths/math.vector.js";
import { Mesh } from "@babylonjs/core/Meshes/mesh.js";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData.js";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode.js";
import type { Scene } from "@babylonjs/core/scene.js";
import { GMOC_TILE_SIZE, tilesXForZoom, tilesYForZoom, wrapLonRad } from "../../format/morton.js";
import { sampleTileBilinear, type QuantizationParams } from "../../format/quantize.js";
import type { GmocSlotSetId, GmocStreamClient } from "../../stream/streamClient.js";
import {
  IDENTITY_PANINI_VERTEX_GLSL,
  type GmocBackendRenderer,
  type GmocRenderFrameParams,
} from "../backendContract.js";

const WGS84_A = 6_378_137.0;
const WGS84_E2 = 0.0066943799901413165;

function buildGl1Vertex(paniniVertexGlsl: string = IDENTITY_PANINI_VERTEX_GLSL): string {
  return /* glsl */ `
precision highp float;
attribute vec3 position;
attribute vec4 color;
varying vec4 vColor;
uniform mat4 viewProjRTE;
uniform vec4 fossPaniniShape;
uniform vec4 fossPaniniPlane;
${paniniVertexGlsl}
void main(void) {
  vColor = color;
  gl_Position = fossPanini(viewProjRTE * vec4(position, 1.0), fossPaniniShape, fossPaniniPlane);
}
`;
}

const GL1_FRAGMENT = /* glsl */ `
precision highp float;
varying vec4 vColor;
void main(void) {
  if (vColor.a < 0.02) discard;
  gl_FragColor = vColor;
}
`;

function registerGl1Shaders(paniniVertexGlsl?: string): string {
  const shaderName = paniniVertexGlsl ? "gmocRibbonGL1Panini" : "gmocRibbonGL1";
  ShaderStore.ShadersStore[`${shaderName}VertexShader`] = buildGl1Vertex(paniniVertexGlsl);
  ShaderStore.ShadersStore[`${shaderName}FragmentShader`] = GL1_FRAGMENT;
  return shaderName;
}

function sampleCpuSlot(
  stream: GmocStreamClient,
  slotId: GmocSlotSetId,
  lonRad: number,
  latRad: number,
  params: QuantizationParams,
): { u: number; v: number; tempNorm: number; salNorm: number; isWet: boolean } | null {
  const snap = stream.getCpuTileSnapshot?.(slotId);
  if (!snap || snap.tiles.size === 0) return null;
  const gU = ((((lonRad + Math.PI) / (Math.PI * 2)) % 1) + 1) % 1;
  const gV = Math.max(0.0002, Math.min(0.9998, (Math.PI * 0.5 - latRad) / Math.PI));
  const ptW = snap.allocator.pageTableWidth;
  const ptH = snap.allocator.pageTableHeight;
  const cx = Math.min(ptW - 1, Math.floor(gU * ptW));
  const cy = Math.min(ptH - 1, Math.floor(gV * ptH));
  const off = (cy * ptW + cx) * 4;
  const valid = snap.allocator.pageTableBytes[off + 3]!;
  if (valid < 128) return null;

  const zRes = snap.allocator.pageTableBytes[off + 2]!;
  const tx = tilesXForZoom(zRes);
  const ty = tilesYForZoom(zRes);
  const gxF = gU * tx;
  const gyF = gV * ty;
  const tileX = Math.min(tx - 1, Math.floor(gxF));
  const tileY = Math.min(ty - 1, Math.floor(gyF));
  const fx = gxF - tileX;
  const fy = gyF - tileY;

  for (const [, rgba] of snap.tiles) {
    // Fast lookup via active tile scan only on fallback tier; check tileKey directly when matched
    void rgba;
    break;
  }
  const slabs = stream.getActiveSlabs();
  const tIdx = slotId === 1 || slotId === 3 ? slabs.t1 : slabs.t0;
  // Reconstruct tileKey using exact bit packing
  const part1 = (v: number): number => {
    let x = v & 0xff;
    x = (x | (x << 4)) & 0x0f0f;
    x = (x | (x << 2)) & 0x3333;
    return (x | (x << 1)) & 0x5555;
  };
  const key = (((tIdx & 0xfff) << 20) | ((zRes & 0xf) << 16) | ((part1(tileX) | (part1(tileY) << 1)) & 0xffff)) >>> 0;
  const rgba = snap.tiles.get(key);
  if (!rgba) return null;

  const decoded = sampleTileBilinear(rgba, fx, fy, params, GMOC_TILE_SIZE, 1);
  if (!decoded.isWet) return { u: 0, v: 0, tempNorm: 0, salNorm: 0, isWet: false };
  const tempNorm = Math.max(0, Math.min(1, (decoded.tempC - params.tMin) / Math.max(1e-6, params.tMax - params.tMin)));
  const salNorm = Math.max(0, Math.min(1, (decoded.salinityPsu - params.sMin) / Math.max(1e-6, params.sMax - params.sMin)));
  return { u: decoded.u, v: decoded.v, tempNorm, salNorm, isWet: true };
}

export function createWebGl1FallbackGmocRenderer(options: {
  readonly scene: Scene;
  readonly stream: GmocStreamClient;
  readonly particleCount: number;
  readonly trailVertices: number;
  readonly parent: TransformNode | null;
  readonly layerMask: number;
  readonly paniniVertexGlsl?: string;
}): GmocBackendRenderer {
  const shaderName = registerGl1Shaders(options.paniniVertexGlsl);
  const { scene, stream, parent, layerMask } = options;
  const particleCount = Math.min(3072, options.particleCount);
  const K = Math.min(8, options.trailVertices);

  // Build dynamic ribbon mesh: each particle = (K - 1) quads = 2 * K vertices
  const vertsPerParticle = 2 * K;
  const totalVerts = particleCount * vertsPerParticle;
  const positions = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 4);
  const indices = new Uint32Array(particleCount * (K - 1) * 6);

  let idxOff = 0;
  for (let p = 0; p < particleCount; p++) {
    const vBase = p * vertsPerParticle;
    for (let s = 0; s < K - 1; s++) {
      const i0 = vBase + s * 2;
      indices[idxOff++] = i0;
      indices[idxOff++] = i0 + 1;
      indices[idxOff++] = i0 + 2;
      indices[idxOff++] = i0 + 1;
      indices[idxOff++] = i0 + 3;
      indices[idxOff++] = i0 + 2;
    }
  }

  const mesh = new Mesh("gmoc-ribbons-webgl1", scene);
  const vd = new VertexData();
  vd.positions = positions;
  vd.colors = colors;
  vd.indices = indices;
  vd.applyToMesh(mesh, true);
  mesh.alwaysSelectAsActiveMesh = true;
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = true;
  mesh.layerMask = layerMask;
  if (parent) mesh.parent = parent;

  const material = new ShaderMaterial(
    "gmoc-ribbon-gl1-mat",
    scene,
    { vertex: shaderName, fragment: shaderName },
    {
      attributes: ["position", "color"],
      uniforms: ["viewProjRTE", "fossPaniniShape", "fossPaniniPlane"],
      needAlphaBlending: true,
      needAlphaTesting: false,
    },
  );
  material.backFaceCulling = false;
  material.depthFunction = scene.getEngine().useReverseDepthBuffer ? Constants.GEQUAL : Constants.LEQUAL;
  material.disableDepthWrite = true;
  material.alphaMode = Constants.ALPHA_COMBINE;
  mesh.material = material;

  // Particle ring buffers in CPU memory
  const ringLon = new Float32Array(particleCount * K);
  const ringLat = new Float32Array(particleCount * K);
  const ringSpd = new Float32Array(particleCount * K).fill(-1);
  const ringAge = new Float32Array(particleCount);
  const ringMaxAge = new Float32Array(particleCount);
  const paniniShapeVec = new Vector4();
  const paniniPlaneVec = new Vector4();
  let headIdx = 0;
  let rngState = 0x12345678;
  let needsReset = true;
  let disposed = false;

  const nextRand = (): number => {
    rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
    return rngState / 4294967296;
  };

  function respawn(p: number, frame: GmocRenderFrameParams, isDeep: boolean, params: QuantizationParams): void {
    const sinMin = Math.sin(frame.visibleBounds.latMinRad);
    const sinMax = Math.sin(frame.visibleBounds.latMaxRad);
    const lonMin = frame.visibleBounds.lonMinRad;
    const lonSpan = frame.visibleBounds.lonMaxRad - lonMin;
    const slotId: GmocSlotSetId = isDeep ? 2 : 0;
    const base = p * K;

    for (let attempt = 0; attempt < 4; attempt++) {
      const lon = wrapLonRad(lonMin + nextRand() * lonSpan);
      const lat = Math.asin(Math.max(-0.994, Math.min(0.994, sinMin + nextRand() * (sinMax - sinMin))));
      const sample = sampleCpuSlot(stream, slotId, lon, lat, params);
      if (sample && sample.isWet) {
        const spd = Math.min(1, Math.hypot(sample.u, sample.v) / Math.max(0.05, params.vMax));
        for (let k = 0; k < K; k++) {
          ringLon[base + k] = lon;
          ringLat[base + k] = lat;
          ringSpd[base + k] = Math.max(0.01, spd);
        }
        ringAge[p] = 0;
        ringMaxAge[p] = 50 + nextRand() * 80;
        return;
      }
    }
    for (let k = 0; k < K; k++) ringSpd[base + k] = -1;
    ringAge[p] = 0;
    ringMaxAge[p] = 20;
  }

  return {
    backend: "webgl1",
    particleCount,
    trailVertices: K,

    setVisible(visible: boolean): void {
      if (disposed) return;
      mesh.isVisible = visible;
      mesh.setEnabled(visible);
    },

    resetParticles(): void {
      needsReset = true;
    },

    stepAndUpdate(frame: GmocRenderFrameParams): void {
      if (disposed) return;
      const slabs = stream.getActiveSlabs();
      const shallowParams: QuantizationParams = slabs.shallow
        ? {
            vMax: slabs.shallow.vMax,
            tMin: slabs.shallow.tRange.min,
            tMax: slabs.shallow.tRange.max,
            sMin: slabs.shallow.sRange.min,
            sMax: slabs.shallow.sRange.max,
          }
        : { vMax: frame.shallowVMax, tMin: -2, tMax: 32, sMin: 30, sMax: 38 };
      const deepParams: QuantizationParams = slabs.deep
        ? {
            vMax: slabs.deep.vMax,
            tMin: slabs.deep.tRange.min,
            tMax: slabs.deep.tRange.max,
            sMin: slabs.deep.sRange.min,
            sMax: slabs.deep.sRange.max,
          }
        : shallowParams;

      if (frame.advect || needsReset) {
        const prevHead = headIdx;
        headIdx = (headIdx + 1) % K;
        const dtSim = frame.dtSimSeconds * frame.advectScale;

        for (let p = 0; p < particleCount; p++) {
          const isDeep = frame.dualDepth && (p & 1) === 1;
          const qParams = isDeep ? deepParams : shallowParams;
          const slotId: GmocSlotSetId = isDeep ? 2 : 0;
          const base = p * K;
          if (needsReset || ringSpd[base + prevHead]! <= 0 || ringAge[p]! >= ringMaxAge[p]!) {
            respawn(p, frame, isDeep, qParams);
            continue;
          }
          const lon = ringLon[base + prevHead]!;
          const lat = ringLat[base + prevHead]!;
          const s1 = sampleCpuSlot(stream, slotId, lon, lat, qParams);
          if (!s1 || !s1.isWet) {
            respawn(p, frame, isDeep, qParams);
            continue;
          }
          const dLat1 = (s1.v / WGS84_A) * dtSim;
          const dLon1 = (s1.u / (WGS84_A * Math.max(0.087, Math.cos(lat)))) * dtSim;
          const midLon = wrapLonRad(lon + 0.5 * dLon1);
          const midLat = Math.max(-1.46, Math.min(1.46, lat + 0.5 * dLat1));
          const s2 = sampleCpuSlot(stream, slotId, midLon, midLat, qParams);
          if (!s2 || !s2.isWet) {
            respawn(p, frame, isDeep, qParams);
            continue;
          }
          ringLon[base + headIdx] = wrapLonRad(lon + (s2.u / (WGS84_A * Math.max(0.087, Math.cos(midLat)))) * dtSim);
          ringLat[base + headIdx] = Math.max(-1.46, Math.min(1.46, lat + (s2.v / WGS84_A) * dtSim));
          ringSpd[base + headIdx] = Math.min(1, Math.hypot(s2.u, s2.v) / Math.max(0.05, qParams.vMax));
          ringAge[p] = ringAge[p]! + 1;
        }
        needsReset = false;
      }

      // Rebuild world-space camera-relative ribbon geometry
      const camX = frame.camEcefHi[0] + frame.camEcefLo[0];
      const camY = frame.camEcefHi[1] + frame.camEcefLo[1];
      const camZ = frame.camEcefHi[2] + frame.camEcefLo[2];
      const halfWidthM = Math.max(1200, frame.shallowAltOffsetM * 1.4);

      for (let p = 0; p < particleCount; p++) {
        const isDeep = frame.dualDepth && (p & 1) === 1;
        const altM = isDeep ? frame.deepAltOffsetM : frame.shallowAltOffsetM;
        const base = p * K;
        const vBase = p * vertsPerParticle;
        const alive = ringSpd[base + headIdx]! > 0;
        for (let step = 0; step < K; step++) {
          const slot = (headIdx + K - step) % K;
          const prevSlot = (headIdx + K - Math.max(0, step - 1)) % K;
          const lon = ringLon[base + slot]!;
          const lat = ringLat[base + slot]!;
          const spd = ringSpd[base + slot]!;
          const sinLat = Math.sin(lat);
          const cosLat = Math.cos(lat);
          const sinLon = Math.sin(lon);
          const cosLon = Math.cos(lon);
          const n = WGS84_A / Math.sqrt(Math.max(0.5, 1 - WGS84_E2 * sinLat * sinLat));
          const px = (n + altM) * cosLat * cosLon - camX;
          const py = (n + altM) * cosLat * sinLon - camY;
          const pz = (n * (1 - WGS84_E2) + altM) * sinLat - camZ;

          // Local tangent perpendicular on ellipsoid surface
          const pLon = ringLon[base + prevSlot]!;
          const pLat = ringLat[base + prevSlot]!;
          const dLon = pLon - lon;
          const dLat = pLat - lat;
          const len = Math.hypot(dLon * cosLat, dLat) || 1;
          const perpEast = -dLat / len;
          const perpNorth = (dLon * cosLat) / len;
          const w = alive && spd > 0 ? halfWidthM * (1 - step / K) : 0;

          const ex = -sinLon;
          const ey = cosLon;
          const nx = -sinLat * cosLon;
          const ny = -sinLat * sinLon;
          const nz = cosLat;
          const ox = (perpEast * ex + perpNorth * nx) * w;
          const oy = (perpEast * ey + perpNorth * ny) * w;
          const oz = perpNorth * nz * w;

          const v0 = vBase + step * 2;
          const v1 = v0 + 1;
          positions[v0 * 3] = px - ox;
          positions[v0 * 3 + 1] = py - oy;
          positions[v0 * 3 + 2] = pz - oz;
          positions[v1 * 3] = px + ox;
          positions[v1 * 3 + 1] = py + oy;
          positions[v1 * 3 + 2] = pz + oz;

          const r = isDeep ? 0.2 : 0.92;
          const g = isDeep ? 0.78 : 0.95;
          const b = 1.0;
          const a = alive && spd > 0 ? (1 - step / K) * frame.opacity * 0.85 : 0;
          colors[v0 * 4] = r;
          colors[v0 * 4 + 1] = g;
          colors[v0 * 4 + 2] = b;
          colors[v0 * 4 + 3] = a;
          colors[v1 * 4] = r;
          colors[v1 * 4 + 1] = g;
          colors[v1 * 4 + 2] = b;
          colors[v1 * 4 + 3] = a;
        }
      }

      mesh.updateVerticesData(VertexBuffer.PositionKind, positions);
      mesh.updateVerticesData(VertexBuffer.ColorKind, colors);
      paniniShapeVec.set(frame.paniniShape[0], frame.paniniShape[1], frame.paniniShape[2], frame.paniniShape[3]);
      paniniPlaneVec.set(frame.paniniPlane[0], frame.paniniPlane[1], frame.paniniPlane[2], frame.paniniPlane[3]);
      material.setMatrix("viewProjRTE", frame.viewProjRTE as Matrix);
      material.setVector4("fossPaniniShape", paniniShapeVec);
      material.setVector4("fossPaniniPlane", paniniPlaneVec);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      mesh.dispose(false, false);
      material.dispose(true, false);
    },
  };
}
