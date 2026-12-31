/**
 * WebGL2 1-Row Ring-Buffer RTT + single-draw-call instanced ribbon renderer.
 *
 * Strictly feedback-loop-safe across Chrome, Safari/iOS, Firefox, and ANGLE:
 *   1. Ping-pong `headA <-> headB` (`rowWidth x numBands`, only N pixels shaded)
 *   2. Scissored 1-band blit from `headB` into row band `headIdx` of `trailRingTex`
 *   3. Single instanced ribbon draw call reading `trailRingTex` via `texelFetch`
 */

import { VertexBuffer } from "@babylonjs/core/Buffers/buffer.js";
import { Constants } from "@babylonjs/core/Engines/constants.js";
import type { AbstractEngine } from "@babylonjs/core/Engines/abstractEngine.js";
import "@babylonjs/core/Engines/Extensions/engine.renderTarget.js";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore.js";
import type { Effect } from "@babylonjs/core/Materials/effect.js";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial.js";
import { Texture } from "@babylonjs/core/Materials/Textures/texture.js";
import type { RenderTargetWrapper } from "@babylonjs/core/Engines/renderTargetWrapper.js";
import { Matrix, Vector3, Vector4 } from "@babylonjs/core/Maths/math.vector.js";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode.js";
import type { Scene } from "@babylonjs/core/scene.js";
import type { GmocAtlasGpuResources } from "../atlasResources.js";
import type { GmocBackendRenderer, GmocRenderFrameParams } from "../backendContract.js";
import { buildRibbonTemplateMesh } from "../webgpu/webgpuRenderer.js";
import {
  GMOC_ADVECT_FRAGMENT_GLSL,
  GMOC_BLIT_FRAGMENT_GLSL,
  GMOC_FULLSCREEN_VERTEX_GLSL,
} from "./advectRow.glsl.js";
import { buildGmocRibbonVertexGlsl, GMOC_RIBBON_FRAGMENT_GLSL } from "./ribbonRender.glsl.js";

const ADVECT_SHADER = "gmocAdvectGL2";
const BLIT_SHADER = "gmocBlitGL2";

let gl2BaseRegistered = false;
function registerGl2Shaders(paniniVertexGlsl?: string): string {
  if (!gl2BaseRegistered) {
    gl2BaseRegistered = true;
    ShaderStore.ShadersStore[`${ADVECT_SHADER}VertexShader`] = GMOC_FULLSCREEN_VERTEX_GLSL;
    ShaderStore.ShadersStore[`${ADVECT_SHADER}FragmentShader`] = GMOC_ADVECT_FRAGMENT_GLSL;
    ShaderStore.ShadersStore[`${BLIT_SHADER}VertexShader`] = GMOC_FULLSCREEN_VERTEX_GLSL;
    ShaderStore.ShadersStore[`${BLIT_SHADER}FragmentShader`] = GMOC_BLIT_FRAGMENT_GLSL;
  }
  const ribbonShader = paniniVertexGlsl ? "gmocRibbonGL2Panini" : "gmocRibbonGL2";
  ShaderStore.ShadersStore[`${ribbonShader}VertexShader`] = buildGmocRibbonVertexGlsl(paniniVertexGlsl);
  ShaderStore.ShadersStore[`${ribbonShader}FragmentShader`] = GMOC_RIBBON_FRAGMENT_GLSL;
  return ribbonShader;
}

type WebGl2EngineInternal = AbstractEngine & {
  _gl?: WebGL2RenderingContext;
  createEffect: (
    baseName: { vertex: string; fragment: string },
    attributesNamesOrOptions: {
      attributes: string[];
      uniformsNames: string[];
      samplers: string[];
      defines: string;
    },
    engine: AbstractEngine,
  ) => Effect;
  enableEffect: (effect: Effect) => void;
  bindBuffers: (vertexBuffers: Record<string, VertexBuffer>, indexBuffer: null, effect: Effect) => void;
  drawArraysType: (fillMode: number, verticesStart: number, verticesCount: number, instancesCount?: number) => void;
  bindFramebuffer: (texture: RenderTargetWrapper, faceIndex?: number, requiredWidth?: number, requiredHeight?: number, forceFullscreenViewport?: boolean) => void;
  unBindFramebuffer: (texture: RenderTargetWrapper, disableGenerateMipMaps?: boolean) => void;
  createRenderTargetTexture: (
    size: { width: number; height: number },
    options: {
      format: number;
      type: number;
      generateMipMaps: boolean;
      samplingMode: number;
      generateDepthBuffer: boolean;
      generateStencilBuffer: boolean;
    },
  ) => RenderTargetWrapper;
  setDepthBuffer: (enable: boolean) => void;
  setDepthWrite: (enable: boolean) => void;
  setAlphaMode: (mode: number) => void;
  setState: (culling: boolean) => void;
};

export function createWebGl2GmocRenderer(options: {
  readonly scene: Scene;
  readonly atlas: GmocAtlasGpuResources;
  readonly particleCount: number;
  readonly trailVertices: number;
  readonly parent: TransformNode | null;
  readonly layerMask: number;
  readonly paniniVertexGlsl?: string;
}): GmocBackendRenderer {
  const ribbonShader = registerGl2Shaders(options.paniniVertexGlsl);

  const { scene, atlas, particleCount, trailVertices, parent, layerMask } = options;
  const engine = scene.getEngine() as WebGl2EngineInternal;
  const caps = engine.getCaps();
  const maxTexSize = Math.min(4096, caps.maxTextureSize || 2048);

  const rowWidth = Math.min(2048, maxTexSize);
  const numBands = Math.max(1, Math.ceil(particleCount / rowWidth));
  const ringHeight = numBands * trailVertices;

  const texType = caps.textureFloatRender
    ? Constants.TEXTURETYPE_FLOAT
    : caps.textureHalfFloatRender
      ? Constants.TEXTURETYPE_HALF_FLOAT
      : Constants.TEXTURETYPE_UNSIGNED_BYTE;

  const rttOpts = {
    format: Constants.TEXTUREFORMAT_RGBA,
    type: texType,
    generateMipMaps: false,
    samplingMode: Texture.NEAREST_SAMPLINGMODE,
    generateDepthBuffer: false,
    generateStencilBuffer: false,
  };

  let headA = engine.createRenderTargetTexture({ width: rowWidth, height: numBands }, rttOpts);
  let headB = engine.createRenderTargetTexture({ width: rowWidth, height: numBands }, rttOpts);
  const trailRing = engine.createRenderTargetTexture({ width: rowWidth, height: ringHeight }, rttOpts);

  if (headA.texture) headA.texture.label = "gmoc-gl2-head-a";
  if (headB.texture) headB.texture.label = "gmoc-gl2-head-b";
  if (trailRing.texture) trailRing.texture.label = "gmoc-gl2-trail-ring";

  // Wrap trailRing's internal texture in a non-owning Babylon Texture for ShaderMaterial binding
  const trailRingTexWrapper = new Texture(null, scene, true, false, Texture.NEAREST_SAMPLINGMODE);
  trailRingTexWrapper.name = "gmoc-gl2-trail-ring-sampler";
  trailRingTexWrapper._texture = trailRing.texture;
  trailRingTexWrapper.wrapU = Texture.CLAMP_ADDRESSMODE;
  trailRingTexWrapper.wrapV = Texture.CLAMP_ADDRESSMODE;

  // Fullscreen quad vertex buffer for advection & 1-band scissored blit
  const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
  const quadVbo = new VertexBuffer(engine, quadVerts, "position", false, false, 2, false);
  const quadBuffers: Record<string, VertexBuffer> = { position: quadVbo };

  const advectEffect = engine.createEffect(
    { vertex: ADVECT_SHADER, fragment: ADVECT_SHADER },
    {
      attributes: ["position"],
      uniformsNames: ["uGrid", "uStep", "uAtlas", "uSpawnGeo", "uSpawnCone", "uFlags"],
      samplers: [
        "prevHeadTex",
        "atlasS0",
        "pageTableS0",
        "atlasS1",
        "pageTableS1",
        "atlasD0",
        "pageTableD0",
        "atlasD1",
        "pageTableD1",
      ],
      defines: "",
    },
    engine,
  );

  const blitEffect = engine.createEffect(
    { vertex: BLIT_SHADER, fragment: BLIT_SHADER },
    {
      attributes: ["position"],
      uniformsNames: [],
      samplers: ["srcTex"],
      defines: "",
    },
    engine,
  );

  const material = new ShaderMaterial(
    "gmoc-ribbon-gl2-mat",
    scene,
    { vertex: ribbonShader, fragment: ribbonShader },
    {
      attributes: ["position"],
      uniforms: [
        "viewProjRTE",
        "fossPaniniShape",
        "fossPaniniPlane",
        "camEcefHi",
        "camEcefLo",
        "ribbonGeom",
        "ribbonStyle",
        "ringLayout",
        "paletteParams",
      ],
      samplers: ["trailRingTex"],
      defines: ["#define WEBGL2"],
      needAlphaBlending: true,
      needAlphaTesting: false,
    },
  );
  material.backFaceCulling = false;
  material.depthFunction = engine.useReverseDepthBuffer ? Constants.GEQUAL : Constants.LEQUAL;
  material.disableDepthWrite = true;
  material.alphaMode = Constants.ALPHA_COMBINE;
  material.setTexture("trailRingTex", trailRingTexWrapper);

  const mesh = buildRibbonTemplateMesh(
    "gmoc-ribbons-webgl2",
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
  const layoutVec = new Vector4();
  const paletteVec = new Vector4();
  const paniniShapeVec = new Vector4();
  const paniniPlaneVec = new Vector4();

  let headIdx = 0;
  let frameCounter = 1;
  let needsReset = true;
  let disposed = false;

  function runAdvectAndBlit(frame: GmocRenderFrameParams): void {
    if (!advectEffect.isReady() || !blitEffect.isReady()) return;
    const gl = engine._gl;

    // Pass 1a: Ping-pong headA -> headB (only rowWidth x numBands = N pixels!)
    engine.bindFramebuffer(headB, 0, rowWidth, numBands, true);
    engine.setState(false);
    engine.setDepthBuffer(false);
    engine.setDepthWrite(false);
    engine.setAlphaMode(Constants.ALPHA_DISABLE);

    engine.enableEffect(advectEffect);
    advectEffect._bindTexture("prevHeadTex", headA.texture);
    advectEffect.setTexture("atlasS0", atlas.getSlot(0).atlas);
    advectEffect.setTexture("pageTableS0", atlas.getSlot(0).pageTable);
    advectEffect.setTexture("atlasS1", atlas.getSlot(1).atlas);
    advectEffect.setTexture("pageTableS1", atlas.getSlot(1).pageTable);
    advectEffect.setTexture("atlasD0", atlas.getSlot(2).atlas);
    advectEffect.setTexture("pageTableD0", atlas.getSlot(2).pageTable);
    advectEffect.setTexture("atlasD1", atlas.getSlot(3).atlas);
    advectEffect.setTexture("pageTableD1", atlas.getSlot(3).pageTable);

    advectEffect.setFloat4("uGrid", rowWidth, numBands, particleCount, frameCounter);
    advectEffect.setFloat4("uStep", frame.dtSimSeconds, frame.timeFrac, frame.dualDepth ? 1 : 0, needsReset ? 1 : 0);
    advectEffect.setFloat4("uAtlas", frame.shallowVMax, frame.deepVMax, 1 / atlas.slotsPerSide, frame.advectScale);
    advectEffect.setFloat4(
      "uSpawnGeo",
      frame.visibleBounds.lonMinRad,
      frame.visibleBounds.lonMaxRad,
      frame.visibleBounds.latMinRad,
      frame.visibleBounds.latMaxRad,
    );
    advectEffect.setFloat4(
      "uSpawnCone",
      frame.visibleBounds.centerDir[0],
      frame.visibleBounds.centerDir[1],
      frame.visibleBounds.centerDir[2],
      Math.cos(Math.min(Math.PI, frame.visibleBounds.coneHalfAngleRad * 1.15)),
    );
    advectEffect.setFloat4("uFlags", frame.visibleBounds.globalWrap ? 1 : 0, frame.advect ? 1 : 0, 0, 0);

    engine.bindBuffers(quadBuffers, null, advectEffect);
    engine.drawArraysType(Constants.MATERIAL_TriangleFillMode, 0, 6);
    engine.unBindFramebuffer(headB, true);

    // Pass 1b: Blit headB into ONLY row band `headIdx` (or all K bands on initial reset) of trailRing
    engine.bindFramebuffer(trailRing, 0, rowWidth, ringHeight, false);
    engine.enableEffect(blitEffect);
    blitEffect._bindTexture("srcTex", headB.texture);
    engine.bindBuffers(quadBuffers, null, blitEffect);

    const startSlot = needsReset ? 0 : headIdx;
    const endSlot = needsReset ? trailVertices - 1 : headIdx;
    if (gl) gl.enable(gl.SCISSOR_TEST);
    for (let slot = startSlot; slot <= endSlot; slot++) {
      const yOffset = slot * numBands;
      if (gl) {
        gl.viewport(0, yOffset, rowWidth, numBands);
        gl.scissor(0, yOffset, rowWidth, numBands);
      }
      engine.drawArraysType(Constants.MATERIAL_TriangleFillMode, 0, 6);
    }
    if (gl) gl.disable(gl.SCISSOR_TEST);
    engine.unBindFramebuffer(trailRing, true);
    engine.setDepthBuffer(true);

    // Swap ping-pong handles
    const tmp = headA;
    headA = headB;
    headB = tmp;
    needsReset = false;
  }

  return {
    backend: "webgl2",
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
        headIdx = (headIdx + 1) % trailVertices;
        frameCounter = (frameCounter + 1) & 0x00ffffff;
        runAdvectAndBlit(frame);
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
      layoutVec.set(rowWidth, numBands, frame.dualDepth ? 1 : 0, frameCounter);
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
      material.setVector4("ringLayout", layoutVec);
      material.setVector4("paletteParams", paletteVec);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      mesh.dispose(false, false);
      material.dispose(true, false);
      trailRingTexWrapper._texture = null;
      trailRingTexWrapper.dispose();
      quadVbo.dispose();
      headA.dispose();
      headB.dispose();
      trailRing.dispose();
    },
  };
}
