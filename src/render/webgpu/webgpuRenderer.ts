/**
 * WebGPU compute + single-draw-call instanced 3D ECEF ribbon renderer for `@foss-earth/gmoc`.
 *
 * Uses Babylon's `ComputeShader`, `StorageBuffer`, `UniformBuffer`, and WGSL `ShaderMaterial`
 * via strict submodule imports (zero `@babylonjs/core` barrel imports).
 */

import { StorageBuffer } from "@babylonjs/core/Buffers/storageBuffer.js";
import { ComputeShader } from "@babylonjs/core/Compute/computeShader.js";
import { Constants } from "@babylonjs/core/Engines/constants.js";
import "@babylonjs/core/Engines/WebGPU/Extensions/engine.computeShader.js";
import type { WebGPUEngine } from "@babylonjs/core/Engines/webgpuEngine.js";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore.js";
import { ShaderLanguage } from "@babylonjs/core/Materials/shaderLanguage.js";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial.js";
import { UniformBuffer } from "@babylonjs/core/Materials/uniformBuffer.js";
import { TextureSampler } from "@babylonjs/core/Materials/Textures/textureSampler.js";
import { Matrix, Vector3, Vector4 } from "@babylonjs/core/Maths/math.vector.js";
import { Mesh } from "@babylonjs/core/Meshes/mesh.js";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData.js";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode.js";
import type { Scene } from "@babylonjs/core/scene.js";
import type { GmocAtlasGpuResources } from "../atlasResources.js";
import type { GmocBackendRenderer, GmocRenderFrameParams } from "../backendContract.js";
import { GMOC_PARTICLE_COMPUTE_WGSL } from "./particleCompute.wgsl.js";
import { buildGmocRibbonVertexWgsl, GMOC_RIBBON_FRAGMENT_WGSL } from "./ribbonRender.wgsl.js";

const COMPUTE_SHADER_NAME = "gmocParticleCompute";

let computeRegistered = false;
function registerShaders(paniniVertexWgsl?: string): string {
  if (!computeRegistered) {
    computeRegistered = true;
    ShaderStore.ShadersStoreWGSL[`${COMPUTE_SHADER_NAME}ComputeShader`] = GMOC_PARTICLE_COMPUTE_WGSL;
  }
  const ribbonName = paniniVertexWgsl ? "gmocRibbonWGSLPanini" : "gmocRibbonWGSL";
  ShaderStore.ShadersStoreWGSL[`${ribbonName}VertexShader`] = buildGmocRibbonVertexWgsl(paniniVertexWgsl);
  ShaderStore.ShadersStoreWGSL[`${ribbonName}FragmentShader`] = GMOC_RIBBON_FRAGMENT_WGSL;
  return ribbonName;
}

/** Build the unit trail-strip template mesh (`2 * K` vertices, `6 * (K - 1)` indices) drawn with `forcedInstanceCount`. */
export function buildRibbonTemplateMesh(
  name: string,
  scene: Scene,
  trailVertices: number,
  particleCount: number,
  parent: TransformNode | null,
  layerMask: number,
): Mesh {
  const positions: number[] = [];
  const indices: number[] = [];
  for (let step = 0; step < trailVertices; step++) {
    positions.push(step, -1, 0);
    positions.push(step, 1, 0);
    if (step < trailVertices - 1) {
      const i0 = step * 2;
      const i1 = i0 + 1;
      const i2 = i0 + 2;
      const i3 = i0 + 3;
      indices.push(i0, i1, i2, i1, i3, i2);
    }
  }

  const mesh = new Mesh(name, scene);
  const vd = new VertexData();
  vd.positions = positions;
  vd.indices = indices;
  vd.applyToMesh(mesh, false);

  mesh.forcedInstanceCount = particleCount;
  mesh.alwaysSelectAsActiveMesh = true;
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = true;
  mesh.layerMask = layerMask;
  if (parent) mesh.parent = parent;
  return mesh;
}

export function createWebGpuGmocRenderer(options: {
  readonly scene: Scene;
  readonly atlas: GmocAtlasGpuResources;
  readonly particleCount: number;
  readonly trailVertices: number;
  readonly parent: TransformNode | null;
  readonly layerMask: number;
  readonly paniniVertexWgsl?: string;
}): GmocBackendRenderer {
  const ribbonShaderName = registerShaders(options.paniniVertexWgsl);

  const { scene, atlas, particleCount, trailVertices, parent, layerMask } = options;
  const engine = scene.getEngine() as WebGPUEngine;

  // Storage buffers:
  //   particleMeta: N * 16 bytes
  //   trailRing:    N * K * 16 bytes
  const metaInit = new Float32Array(particleCount * 4);
  for (let i = 0; i < particleCount; i++) {
    metaInit[i * 4] = 0;
    metaInit[i * 4 + 1] = 0; // maxAge <= 0 triggers clean viewport respawn on frame 1
    metaInit[i * 4 + 2] = i & 1;
    metaInit[i * 4 + 3] = (i * 2654435761) & 0xffffff;
  }
  const ringInit = new Float32Array(particleCount * trailVertices * 4);
  for (let i = 0; i < particleCount * trailVertices; i++) {
    ringInit[i * 4 + 2] = -1; // hidden until spawned
  }

  const metaBuffer = new StorageBuffer(
    engine,
    metaInit.byteLength,
    Constants.BUFFER_CREATIONFLAG_STORAGE | Constants.BUFFER_CREATIONFLAG_READWRITE,
    "gmoc-particle-meta",
  );
  metaBuffer.update(metaInit);

  const trailBuffer = new StorageBuffer(
    engine,
    ringInit.byteLength,
    Constants.BUFFER_CREATIONFLAG_STORAGE | Constants.BUFFER_CREATIONFLAG_READWRITE,
    "gmoc-trail-ring",
  );
  trailBuffer.update(ringInit);

  // Uniform buffer for ComputeShader SimParams (6 x vec4 = 96 bytes)
  const simParamsUbo = new UniformBuffer(engine, undefined, true, "gmoc-sim-params");
  simParamsUbo.addUniform("counts", 4);
  simParamsUbo.addUniform("stepInfo", 4);
  simParamsUbo.addUniform("atlasInfo", 4);
  simParamsUbo.addUniform("spawnGeo", 4);
  simParamsUbo.addUniform("spawnCone", 4);
  simParamsUbo.addUniform("flags", 4);
  simParamsUbo.create();

  const linearSampler = new TextureSampler();
  linearSampler.setParameters(
    Constants.TEXTURE_CLAMP_ADDRESSMODE,
    Constants.TEXTURE_CLAMP_ADDRESSMODE,
    Constants.TEXTURE_CLAMP_ADDRESSMODE,
    undefined,
    Constants.TEXTURE_BILINEAR_SAMPLINGMODE,
  );
  const nearestSampler = new TextureSampler();
  nearestSampler.setParameters(
    Constants.TEXTURE_CLAMP_ADDRESSMODE,
    Constants.TEXTURE_CLAMP_ADDRESSMODE,
    Constants.TEXTURE_CLAMP_ADDRESSMODE,
    undefined,
    Constants.TEXTURE_NEAREST_SAMPLINGMODE,
  );

  const compute = new ComputeShader(
    "gmoc-particle-compute",
    engine,
    { compute: COMPUTE_SHADER_NAME },
    {
      bindingsMapping: {
        params: { group: 0, binding: 0 },
        particleMeta: { group: 0, binding: 1 },
        trailRing: { group: 0, binding: 2 },
        linearSampler: { group: 0, binding: 3 },
        nearestSampler: { group: 0, binding: 4 },
        atlasS0: { group: 0, binding: 5 },
        pageTableS0: { group: 0, binding: 6 },
        atlasS1: { group: 0, binding: 7 },
        pageTableS1: { group: 0, binding: 8 },
        atlasD0: { group: 0, binding: 9 },
        pageTableD0: { group: 0, binding: 10 },
        atlasD1: { group: 0, binding: 11 },
        pageTableD1: { group: 0, binding: 12 },
      },
    },
  );

  compute.setUniformBuffer("params", simParamsUbo);
  compute.setStorageBuffer("particleMeta", metaBuffer);
  compute.setStorageBuffer("trailRing", trailBuffer);
  compute.setTextureSampler("linearSampler", linearSampler);
  compute.setTextureSampler("nearestSampler", nearestSampler);
  compute.setTexture("atlasS0", atlas.getSlot(0).atlas, false);
  compute.setTexture("pageTableS0", atlas.getSlot(0).pageTable, false);
  compute.setTexture("atlasS1", atlas.getSlot(1).atlas, false);
  compute.setTexture("pageTableS1", atlas.getSlot(1).pageTable, false);
  compute.setTexture("atlasD0", atlas.getSlot(2).atlas, false);
  compute.setTexture("pageTableD0", atlas.getSlot(2).pageTable, false);
  compute.setTexture("atlasD1", atlas.getSlot(3).atlas, false);
  compute.setTexture("pageTableD1", atlas.getSlot(3).pageTable, false);

  const material = new ShaderMaterial(
    "gmoc-ribbon-wgsl-mat",
    scene,
    { vertex: ribbonShaderName, fragment: ribbonShaderName },
    {
      shaderLanguage: ShaderLanguage.WGSL,
      attributes: ["position"],
      uniforms: ["viewProjRTE", "fossPaniniShape", "fossPaniniPlane", "camEcefHi", "camEcefLo", "ribbonGeom", "ribbonStyle", "paletteParams"],
      storageBuffers: ["trailRing", "particleMeta"],
      needAlphaBlending: true,
      needAlphaTesting: false,
    },
  );
  material.backFaceCulling = false;
  material.depthFunction = engine.useReverseDepthBuffer ? Constants.GEQUAL : Constants.LEQUAL;
  material.disableDepthWrite = true;
  material.alphaMode = Constants.ALPHA_COMBINE;
  material.setStorageBuffer("trailRing", trailBuffer);
  material.setStorageBuffer("particleMeta", metaBuffer);

  const mesh = buildRibbonTemplateMesh(
    "gmoc-ribbons-webgpu",
    scene,
    trailVertices,
    particleCount,
    parent,
    layerMask,
  );
  mesh.material = material;

  const camHiVec = new Vector3();
  const camLoVec = new Vector3();
  const geomVec = new Vector4();
  const styleVec = new Vector4();
  const paletteVec = new Vector4();
  const paniniShapeVec = new Vector4();
  const paniniPlaneVec = new Vector4();

  let headIdx = 0;
  let frameSeed = 1;
  let needsReset = true;
  let disposed = false;

  const workgroupsX = Math.ceil(particleCount / 64);

  return {
    backend: "webgpu",
    particleCount,
    trailVertices,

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

      if (frame.advect || needsReset) {
        const prevHead = headIdx;
        headIdx = (headIdx + 1) % trailVertices;
        frameSeed = (frameSeed + 1) & 0x7fffffff;

        simParamsUbo.updateFloat4("counts", particleCount, trailVertices, headIdx, prevHead);
        simParamsUbo.updateFloat4(
          "stepInfo",
          frame.dtSimSeconds,
          frame.timeFrac,
          frame.dualDepth ? 1 : 0,
          frameSeed,
        );
        simParamsUbo.updateFloat4(
          "atlasInfo",
          frame.shallowVMax,
          frame.deepVMax,
          1 / atlas.slotsPerSide,
          needsReset ? 1 : 0,
        );
        simParamsUbo.updateFloat4(
          "spawnGeo",
          frame.visibleBounds.lonMinRad,
          frame.visibleBounds.lonMaxRad,
          frame.visibleBounds.latMinRad,
          frame.visibleBounds.latMaxRad,
        );
        simParamsUbo.updateFloat4(
          "spawnCone",
          frame.visibleBounds.centerDir[0],
          frame.visibleBounds.centerDir[1],
          frame.visibleBounds.centerDir[2],
          Math.cos(Math.min(Math.PI, frame.visibleBounds.coneHalfAngleRad * 1.15)),
        );
        simParamsUbo.updateFloat4(
          "flags",
          frame.visibleBounds.globalWrap ? 1 : 0,
          frame.advectScale,
          frame.advect ? 1.0 : 0.0,
          0,
        );
        simParamsUbo.update();

        if (compute.isReady()) {
          compute.dispatch(workgroupsX, 1, 1);
          needsReset = false;
        }
      }

      camHiVec.set(frame.camEcefHi[0], frame.camEcefHi[1], frame.camEcefHi[2]);
      camLoVec.set(frame.camEcefLo[0], frame.camEcefLo[1], frame.camEcefLo[2]);
      geomVec.set(trailVertices, headIdx, frame.shallowAltOffsetM, frame.deepAltOffsetM);
      styleVec.set(
        frame.viewportWidthPx,
        frame.viewportHeightPx,
        frame.ribbonWidthPx,
        frame.trailLengthScale,
      );
      paletteVec.set(frame.colorModeIndex, frame.opacity, frame.trailLengthScale, frame.dualDepth ? 1 : 0);

      paniniShapeVec.set(frame.paniniShape[0], frame.paniniShape[1], frame.paniniShape[2], frame.paniniShape[3]);
      paniniPlaneVec.set(frame.paniniPlane[0], frame.paniniPlane[1], frame.paniniPlane[2], frame.paniniPlane[3]);

      material.setMatrix("viewProjRTE", frame.viewProjRTE as Matrix);
      material.setVector4("fossPaniniShape", paniniShapeVec);
      material.setVector4("fossPaniniPlane", paniniPlaneVec);
      material.setVector3("camEcefHi", camHiVec);
      material.setVector3("camEcefLo", camLoVec);
      material.setVector4("ribbonGeom", geomVec);
      material.setVector4("ribbonStyle", styleVec);
      material.setVector4("paletteParams", paletteVec);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      mesh.dispose(false, false);
      material.dispose(true, false);
      metaBuffer.dispose();
      trailBuffer.dispose();
      simParamsUbo.dispose();
    },
  };
}
