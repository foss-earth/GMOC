/**
 * Optional translucent sea-surface scalar field tint (SST / Salinity / Speed)
 * rendered smoothly underneath ocean current ribbons in 1 draw call using the
 * exact same GPU Page Table + Aproned Tile Atlas textures.
 *
 * Dual WGSL (WebGPU) + GLSL (WebGL2/WebGL1) ShaderMaterial with strict submodule imports.
 */

import { Constants } from "@babylonjs/core/Engines/constants.js";
import { ShaderStore } from "@babylonjs/core/Engines/shaderStore.js";
import { ShaderLanguage } from "@babylonjs/core/Materials/shaderLanguage.js";
import { ShaderMaterial } from "@babylonjs/core/Materials/shaderMaterial.js";
import { Matrix, Vector3, Vector4 } from "@babylonjs/core/Maths/math.vector.js";
import { Mesh } from "@babylonjs/core/Meshes/mesh.js";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData.js";
import type { TransformNode } from "@babylonjs/core/Meshes/transformNode.js";
import type { Scene } from "@babylonjs/core/scene.js";
import type { GmocAtlasGpuResources } from "./atlasResources.js";
import { IDENTITY_PANINI_VERTEX_GLSL, IDENTITY_PANINI_VERTEX_WGSL } from "./backendContract.js";

function buildOverlayVertexGlsl(paniniVertexGlsl: string = IDENTITY_PANINI_VERTEX_GLSL): string {
  return /* glsl */ `
precision highp float;
attribute vec3 position;
varying vec2 vLonLat;
uniform mat4 viewProjRTE;
uniform vec4 fossPaniniShape;
uniform vec4 fossPaniniPlane;
uniform vec3 camEcefHi;
uniform vec3 camEcefLo;
uniform float altOffsetM;
const float WGS84_A = 6378137.0;
const float WGS84_E2 = 0.00669437999;
${paniniVertexGlsl}
void main(void) {
  float lon = position.x;
  float lat = position.y;
  vLonLat = vec2(lon, lat);
  float sinLat = sin(lat);
  float cosLat = cos(lat);
  float n = WGS84_A / sqrt(max(0.5, 1.0 - WGS84_E2 * sinLat * sinLat));
  vec3 ecef = vec3((n + altOffsetM) * cosLat * cos(lon), (n + altOffsetM) * cosLat * sin(lon), (n * (1.0 - WGS84_E2) + altOffsetM) * sinLat);
  gl_Position = fossPanini(viewProjRTE * vec4((ecef - camEcefHi) - camEcefLo, 1.0), fossPaniniShape, fossPaniniPlane);
}
`;
}

const FRAGMENT_GLSL = /* glsl */ `
precision highp float;
precision highp sampler2D;
varying vec2 vLonLat;
uniform sampler2D atlasS0;
uniform sampler2D pageTableS0;
uniform sampler2D atlasS1;
uniform sampler2D pageTableS1;
// x: colorMode, y: timeFrac, z: invAtlasSlots, w: opacity
uniform vec4 uOverlay;
const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;
const float HALF_PI = 1.57079632679;

#ifdef WEBGL2
#define GMOC_SAMPLE_LOD0(TEX, UV) textureLod(TEX, UV, 0.0)
#else
#define GMOC_SAMPLE_LOD0(TEX, UV) texture2D(TEX, UV)
#endif

#define SAMPLE_OVERLAY_SLOT(LON_LAT, ATLAS_TEX, PT_TEX, OUT_VEC) \
{ \
  float _gU = fract(((LON_LAT).x + PI) / TWO_PI); \
  float _gV = clamp((HALF_PI - (LON_LAT).y) / PI, 0.0002, 0.9998); \
  vec4 _pt = GMOC_SAMPLE_LOD0(PT_TEX, vec2(_gU, _gV)); \
  if (_pt.a < 0.5) { \
    OUT_VEC = vec4(0.0, 0.0, 0.0, -1.0); \
  } else { \
    float _sx = floor(_pt.r * 255.0 + 0.5); \
    float _sy = floor(_pt.g * 255.0 + 0.5); \
    float _zr = floor(_pt.b * 255.0 + 0.5); \
    float _ty = exp2(_zr); \
    float _tx = 2.0 * _ty; \
    vec2 _localUV = (vec2(1.0) + vec2(fract(_gU * _tx), fract(_gV * _ty)) * 62.0) * (1.0 / 64.0); \
    vec2 _atlasUV = (vec2(_sx, _sy) + _localUV) * uOverlay.z; \
    vec4 _raw = GMOC_SAMPLE_LOD0(ATLAS_TEX, _atlasUV); \
    if (_raw.a <= 0.12) { \
      OUT_VEC = vec4(0.0); \
    } else { \
      vec2 _s = (_raw.rg * 255.0 - vec2(128.0)) * (1.0 / 127.0); \
      float _spd = length(_s * _s); \
      float _sal = max(0.004, (_raw.a * 255.0 - 1.0) * (1.0 / 254.0)); \
      OUT_VEC = vec4(_spd, _raw.b, _sal, smoothstep(0.12, 0.35, _raw.a)); \
    } \
  } \
}

void main(void) {
  vec4 a0;
  vec4 a1;
  SAMPLE_OVERLAY_SLOT(vLonLat, atlasS0, pageTableS0, a0);
  SAMPLE_OVERLAY_SLOT(vLonLat, atlasS1, pageTableS1, a1);
  vec4 s = a0.a < 0.0 ? a1 : (a1.a < 0.0 ? a0 : mix(a0, a1, uOverlay.y));
  if (s.a <= 0.5) discard;
  int mode = int(uOverlay.x + 0.5);
  vec3 col;
  if (mode == 3) {
    col = mix(vec3(0.10, 0.42, 0.72), vec3(0.92, 0.52, 0.36), s.z);
  } else if (mode == 4) {
    col = mix(vec3(0.06, 0.16, 0.36), vec3(0.24, 0.88, 0.96), sqrt(clamp(s.x, 0.0, 1.0)));
  } else {
    col = mix(vec3(0.10, 0.30, 0.78), vec3(0.95, 0.40, 0.18), s.y);
  }
  gl_FragColor = vec4(col, uOverlay.w * clamp(s.a, 0.0, 1.0));
}
`;

function buildOverlayVertexWgsl(paniniVertexWgsl: string = IDENTITY_PANINI_VERTEX_WGSL): string {
  return /* wgsl */ `
attribute position : vec3<f32>;
varying vLonLat : vec2<f32>;
uniform viewProjRTE : mat4x4<f32>;
uniform fossPaniniShape : vec4<f32>;
uniform fossPaniniPlane : vec4<f32>;
uniform camEcefHi : vec3<f32>;
uniform camEcefLo : vec3<f32>;
uniform altOffsetM : f32;
const WGS84_A : f32 = 6378137.0;
const WGS84_E2 : f32 = 0.00669437999;
${paniniVertexWgsl}

@vertex
fn main(input : VertexInputs) -> FragmentInputs {
  let lon = vertexInputs.position.x;
  let lat = vertexInputs.position.y;
  vertexOutputs.vLonLat = vec2<f32>(lon, lat);
  let sinLat = sin(lat);
  let cosLat = cos(lat);
  let n = WGS84_A / sqrt(max(0.5, 1.0 - WGS84_E2 * sinLat * sinLat));
  let ecef = vec3<f32>(
    (n + uniforms.altOffsetM) * cosLat * cos(lon),
    (n + uniforms.altOffsetM) * cosLat * sin(lon),
    (n * (1.0 - WGS84_E2) + uniforms.altOffsetM) * sinLat,
  );
  vertexOutputs.position = fossPanini(
    uniforms.viewProjRTE * vec4<f32>((ecef - uniforms.camEcefHi) - uniforms.camEcefLo, 1.0),
    uniforms.fossPaniniShape,
    uniforms.fossPaniniPlane,
  );
}
`;
}

const FRAGMENT_WGSL = /* wgsl */ `
varying vLonLat : vec2<f32>;
var atlasS0Sampler : sampler;
var atlasS0 : texture_2d<f32>;
var pageTableS0Sampler : sampler;
var pageTableS0 : texture_2d<f32>;
var atlasS1Sampler : sampler;
var atlasS1 : texture_2d<f32>;
var pageTableS1Sampler : sampler;
var pageTableS1 : texture_2d<f32>;
uniform uOverlay : vec4<f32>;

const PI : f32 = 3.14159265359;
const TWO_PI : f32 = 6.28318530718;
const HALF_PI : f32 = 1.57079632679;

fn sampleOne(lonLat : vec2<f32>, atlas : texture_2d<f32>, aSamp : sampler, ptTex : texture_2d<f32>, pSamp : sampler) -> vec4<f32> {
  let gU = fract((lonLat.x + PI) / TWO_PI);
  let gV = clamp((HALF_PI - lonLat.y) / PI, 0.0002, 0.9998);
  let pt = textureSampleLevel(ptTex, pSamp, vec2<f32>(gU, gV), 0.0);
  if (pt.a < 0.5) { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
  let sx = round(pt.r * 255.0);
  let sy = round(pt.g * 255.0);
  let zr = round(pt.b * 255.0);
  let ty = exp2(zr);
  let tx = 2.0 * ty;
  let localUV = (vec2<f32>(1.0) + vec2<f32>(fract(gU * tx), fract(gV * ty)) * 62.0) * (1.0 / 64.0);
  let raw = textureSampleLevel(atlas, aSamp, (vec2<f32>(sx, sy) + localUV) * uniforms.uOverlay.z, 0.0);
  if (raw.a <= 0.12) { return vec4<f32>(0.0); }
  let s = (raw.rg * 255.0 - vec2<f32>(128.0)) * (1.0 / 127.0);
  let spd = length(s * s);
  let sal = max(0.004, (raw.a * 255.0 - 1.0) * (1.0 / 254.0));
  return vec4<f32>(spd, raw.b, sal, smoothstep(0.12, 0.35, raw.a));
}

@fragment
fn main(input : FragmentInputs) -> FragmentOutputs {
  let a0 = sampleOne(input.vLonLat, atlasS0, atlasS0Sampler, pageTableS0, pageTableS0Sampler);
  let a1 = sampleOne(input.vLonLat, atlasS1, atlasS1Sampler, pageTableS1, pageTableS1Sampler);
  var s : vec4<f32>;
  if (a0.a < 0.0) { s = a1; }
  else if (a1.a < 0.0) { s = a0; }
  else { s = mix(a0, a1, uniforms.uOverlay.y); }
  if (s.a <= 0.5) { discard; }
  let mode = i32(round(uniforms.uOverlay.x));
  var col : vec3<f32>;
  if (mode == 3) {
    col = mix(vec3<f32>(0.10, 0.42, 0.72), vec3<f32>(0.92, 0.52, 0.36), s.z);
  } else if (mode == 4) {
    col = mix(vec3<f32>(0.06, 0.16, 0.36), vec3<f32>(0.24, 0.88, 0.96), sqrt(clamp(s.x, 0.0, 1.0)));
  } else {
    col = mix(vec3<f32>(0.10, 0.30, 0.78), vec3<f32>(0.95, 0.40, 0.18), s.y);
  }
  fragmentOutputs.color = vec4<f32>(col, uniforms.uOverlay.w * clamp(s.a, 0.0, 1.0));
}
`;

function registerOverlayShaders(isWebGPU: boolean, paniniVertexGlsl?: string, paniniVertexWgsl?: string): string {
  if (isWebGPU) {
    const name = paniniVertexWgsl ? "gmocScalarOverlayWGSLPanini" : "gmocScalarOverlayWGSL";
    ShaderStore.ShadersStoreWGSL[`${name}VertexShader`] = buildOverlayVertexWgsl(paniniVertexWgsl);
    ShaderStore.ShadersStoreWGSL[`${name}FragmentShader`] = FRAGMENT_WGSL;
    return name;
  }
  const name = paniniVertexGlsl ? "gmocScalarOverlayGLPanini" : "gmocScalarOverlayGL";
  ShaderStore.ShadersStore[`${name}VertexShader`] = buildOverlayVertexGlsl(paniniVertexGlsl);
  ShaderStore.ShadersStore[`${name}FragmentShader`] = FRAGMENT_GLSL;
  return name;
}

export interface GmocScalarOverlay {
  setVisible(visible: boolean): void;
  update(params: {
    viewProjRTE: Matrix;
    paniniShape: readonly [number, number, number, number];
    paniniPlane: readonly [number, number, number, number];
    camEcefHi: readonly [number, number, number];
    camEcefLo: readonly [number, number, number];
    altOffsetM: number;
    colorModeIndex: number;
    timeFrac: number;
    opacity?: number;
  }): void;
  dispose(): void;
}

export function createGmocScalarOverlay(options: {
  readonly scene: Scene;
  readonly atlas: GmocAtlasGpuResources;
  readonly parent: TransformNode | null;
  readonly layerMask: number;
  readonly paniniVertexGlsl?: string;
  readonly paniniVertexWgsl?: string;
}): GmocScalarOverlay {
  const { scene, atlas, parent, layerMask, paniniVertexGlsl, paniniVertexWgsl } = options;
  const isWebGPU = scene.getEngine().isWebGPU;
  const shaderName = registerOverlayShaders(isWebGPU, paniniVertexGlsl, paniniVertexWgsl);

  // Subdivided lon/lat grid shell (256 x 128, sagitta <= 480 m) storing (lonRad, latRad, 0) in position
  const cols = 256;
  const rows = 128;
  const positions: number[] = [];
  const indices: number[] = [];
  for (let r = 0; r <= rows; r++) {
    const lat = (Math.PI * 0.5) - (r / rows) * Math.PI;
    const clampedLat = Math.max(-1.48, Math.min(1.48, lat));
    for (let c = 0; c <= cols; c++) {
      const lon = -Math.PI + (c / cols) * Math.PI * 2;
      positions.push(lon, clampedLat, 0);
    }
  }
  const stride = cols + 1;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i0 = r * stride + c;
      const i1 = i0 + 1;
      const i2 = i0 + stride;
      const i3 = i2 + 1;
      indices.push(i0, i2, i1, i1, i2, i3);
    }
  }

  const mesh = new Mesh("gmoc-scalar-overlay", scene);
  const vd = new VertexData();
  vd.positions = positions;
  vd.indices = indices;
  vd.applyToMesh(mesh, false);
  mesh.alwaysSelectAsActiveMesh = true;
  mesh.isPickable = false;
  mesh.doNotSyncBoundingInfo = true;
  mesh.layerMask = layerMask;
  if (parent) mesh.parent = parent;
  mesh.isVisible = false;
  mesh.setEnabled(false);

  const material = new ShaderMaterial(
    "gmoc-scalar-overlay-mat",
    scene,
    { vertex: shaderName, fragment: shaderName },
    {
      shaderLanguage: isWebGPU ? ShaderLanguage.WGSL : ShaderLanguage.GLSL,
      attributes: ["position"],
      uniforms: ["viewProjRTE", "fossPaniniShape", "fossPaniniPlane", "camEcefHi", "camEcefLo", "altOffsetM", "uOverlay"],
      samplers: ["atlasS0", "pageTableS0", "atlasS1", "pageTableS1"],
      needAlphaBlending: true,
      needAlphaTesting: false,
    },
  );
  material.backFaceCulling = false;
  material.depthFunction = scene.getEngine().useReverseDepthBuffer ? Constants.GEQUAL : Constants.LEQUAL;
  material.disableDepthWrite = true;
  material.alphaMode = Constants.ALPHA_COMBINE;
  material.setTexture("atlasS0", atlas.getSlot(0).atlas);
  material.setTexture("pageTableS0", atlas.getSlot(0).pageTable);
  material.setTexture("atlasS1", atlas.getSlot(1).atlas);
  material.setTexture("pageTableS1", atlas.getSlot(1).pageTable);
  mesh.material = material;

  const hiVec = new Vector3();
  const loVec = new Vector3();
  const overlayVec = new Vector4();
  const paniniShapeVec = new Vector4();
  const paniniPlaneVec = new Vector4();
  let disposed = false;

  return {
    setVisible(visible: boolean): void {
      if (disposed) return;
      mesh.isVisible = visible;
      mesh.setEnabled(visible);
    },

    update(params): void {
      if (disposed || !mesh.isVisible) return;
      hiVec.set(params.camEcefHi[0], params.camEcefHi[1], params.camEcefHi[2]);
      loVec.set(params.camEcefLo[0], params.camEcefLo[1], params.camEcefLo[2]);
      overlayVec.set(params.colorModeIndex, params.timeFrac, 1 / atlas.slotsPerSide, params.opacity ?? 0.24);
      paniniShapeVec.set(params.paniniShape[0], params.paniniShape[1], params.paniniShape[2], params.paniniShape[3]);
      paniniPlaneVec.set(params.paniniPlane[0], params.paniniPlane[1], params.paniniPlane[2], params.paniniPlane[3]);

      material.setMatrix("viewProjRTE", params.viewProjRTE);
      material.setVector4("fossPaniniShape", paniniShapeVec);
      material.setVector4("fossPaniniPlane", paniniPlaneVec);
      material.setVector3("camEcefHi", hiVec);
      material.setVector3("camEcefLo", loVec);
      material.setFloat("altOffsetM", params.altOffsetM);
      material.setVector4("uOverlay", overlayVec);
    },

    dispose(): void {
      if (disposed) return;
      disposed = true;
      mesh.dispose(false, false);
      material.dispose(true, false);
    },
  };
}
