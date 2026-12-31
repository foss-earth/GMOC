/**
 * WebGPU single-draw-call instanced 3D ECEF tapered ribbon shaders (WGSL) for Babylon `ShaderMaterial`.
 *
 * Reads `trailRing` and `particleMeta` directly from GPU storage buffers:
 * - Exact WGS84 ellipsoid ECEF conversion + camera-relative (RTE) `(camHi, camLo)` subtraction
 * - Screen-space perpendicular tangent expansion with speed/depth/head-tail tapering
 * - Automatic segment collapse across respawns (`speedNorm < 0`) and antimeridian wraps (`|dLon| > 1.2`)
 * - Signed-distance soft-edge AA + NASA Perpetual Ocean 2 / AMOC / Temp / Salinity / Speed palettes
 */

import { IDENTITY_PANINI_VERTEX_WGSL } from "../backendContract.js";

export function buildGmocRibbonVertexWgsl(paniniVertexWgsl: string = IDENTITY_PANINI_VERTEX_WGSL): string {
  return /* wgsl */ `
attribute position : vec3<f32>;

varying vSide : f32;
varying vTrailFrac : f32;
varying vSpeedNorm : f32;
varying vDepthFlag : f32;
varying vTempNorm : f32;
varying vSalNorm : f32;
varying vAlive : f32;

uniform viewProjRTE : mat4x4<f32>;
uniform fossPaniniShape : vec4<f32>;
uniform fossPaniniPlane : vec4<f32>;
uniform camEcefHi : vec3<f32>;
uniform camEcefLo : vec3<f32>;
// x: trailLen (K), y: headIdx, z: shallowAltOffsetM, w: deepAltOffsetM
uniform ribbonGeom : vec4<f32>;
// x: viewportWidthPx, y: viewportHeightPx, z: baseWidthPx, w: trailLengthScale
uniform ribbonStyle : vec4<f32>;

var<storage, read> trailRing : array<vec4<f32>>;
var<storage, read> particleMeta : array<vec4<f32>>;

const WGS84_A : f32 = 6378137.0;
const WGS84_E2 : f32 = 0.00669437999;

${paniniVertexWgsl}

fn geodeticToEcefRel(lonRad : f32, latRad : f32, altM : f32) -> vec3<f32> {
  let sinLat = sin(latRad);
  let cosLat = cos(latRad);
  let sinLon = sin(lonRad);
  let cosLon = cos(lonRad);
  let n = WGS84_A / sqrt(max(0.5, 1.0 - WGS84_E2 * sinLat * sinLat));
  let x = (n + altM) * cosLat * cosLon;
  let y = (n + altM) * cosLat * sinLon;
  let z = (n * (1.0 - WGS84_E2) + altM) * sinLat;
  return (vec3<f32>(x, y, z) - uniforms.camEcefHi) - uniforms.camEcefLo;
}

@vertex
fn main(input : VertexInputs) -> FragmentInputs {
  let pIdx = vertexInputs.instanceIndex;
  let K = u32(uniforms.ribbonGeom.x);
  let headIdx = u32(uniforms.ribbonGeom.y);

  // position.x = stepFromHead in [0..K-1], position.y = side in {-1, +1}
  let stepRaw = u32(round(vertexInputs.position.x));
  let side = vertexInputs.position.y;
  let maxStep = max(1u, K - 1u);
  let trailFrac = f32(stepRaw) / f32(maxStep);

  let ringIdx = (headIdx + K - (stepRaw % K)) % K;
  let prevStep = select(stepRaw - 1u, 0u, stepRaw == 0u);
  let nextStep = min(maxStep, stepRaw + 1u);
  let prevRingIdx = (headIdx + K - (prevStep % K)) % K;
  let nextRingIdx = (headIdx + K - (nextStep % K)) % K;

  let base = pIdx * K;
  let cur = trailRing[base + ringIdx];
  let prev = trailRing[base + prevRingIdx];
  let next = trailRing[base + nextRingIdx];
  let pMeta = particleMeta[pIdx];

  let isDeep = pMeta.z > 0.5;
  let age = pMeta.x;
  let maxAge = max(1.0, pMeta.y);
  let lifeFrac = clamp(age / maxAge, 0.0, 1.0);
  let lifeFade = smoothstep(0.0, 0.12, lifeFrac) * (1.0 - smoothstep(0.84, 1.0, lifeFrac));

  // Detect respawn / uninitialized / antimeridian wrap discontinuity
  let invalid = cur.z <= 0.0 || prev.z <= 0.0 || next.z <= 0.0;
  let jumpA = abs(cur.x - prev.x) > 1.2 || abs(cur.y - prev.y) > 0.45;
  let jumpB = abs(next.x - cur.x) > 1.2 || abs(next.y - cur.y) > 0.45;
  let headGap = abs(cur.x - trailRing[base + headIdx].x) > 1.6;
  let collapsed = invalid || jumpA || jumpB || headGap || (trailFrac > clamp(uniforms.ribbonStyle.w, 0.25, 1.0));

  if (collapsed) {
    vertexOutputs.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vertexOutputs.vSide = side;
    vertexOutputs.vTrailFrac = trailFrac;
    vertexOutputs.vSpeedNorm = 0.0;
    vertexOutputs.vDepthFlag = pMeta.z;
    vertexOutputs.vTempNorm = 0.0;
    vertexOutputs.vSalNorm = 0.0;
    vertexOutputs.vAlive = 0.0;
    return vertexOutputs;
  }

  let altM = select(uniforms.ribbonGeom.z, uniforms.ribbonGeom.w, isDeep);
  let pCur = geodeticToEcefRel(cur.x, cur.y, altM);
  let pPrev = geodeticToEcefRel(prev.x, prev.y, altM);
  let pNext = geodeticToEcefRel(next.x, next.y, altM);

  let clipCur = fossPanini(uniforms.viewProjRTE * vec4<f32>(pCur, 1.0), uniforms.fossPaniniShape, uniforms.fossPaniniPlane);
  let clipPrev = fossPanini(uniforms.viewProjRTE * vec4<f32>(pPrev, 1.0), uniforms.fossPaniniShape, uniforms.fossPaniniPlane);
  let clipNext = fossPanini(uniforms.viewProjRTE * vec4<f32>(pNext, 1.0), uniforms.fossPaniniShape, uniforms.fossPaniniPlane);

  if (clipCur.w <= 0.001) {
    vertexOutputs.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vertexOutputs.vSide = side;
    vertexOutputs.vTrailFrac = trailFrac;
    vertexOutputs.vSpeedNorm = 0.0;
    vertexOutputs.vDepthFlag = pMeta.z;
    vertexOutputs.vTempNorm = 0.0;
    vertexOutputs.vSalNorm = 0.0;
    vertexOutputs.vAlive = 0.0;
    return vertexOutputs;
  }

  let ndcCur = clipCur.xy / clipCur.w;
  let ndcPrev = clipPrev.xy / max(0.001, clipPrev.w);
  let ndcNext = clipNext.xy / max(0.001, clipNext.w);

  let vp = max(vec2<f32>(1.0), uniforms.ribbonStyle.xy);
  var dirPx = (ndcPrev - ndcNext) * vp * 0.5;
  let dirLen = length(dirPx);
  if (dirLen < 0.05) {
    // Degenerate zero-length streak right after respawn -> collapse cleanly
    vertexOutputs.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    vertexOutputs.vSide = side;
    vertexOutputs.vTrailFrac = trailFrac;
    vertexOutputs.vSpeedNorm = 0.0;
    vertexOutputs.vDepthFlag = pMeta.z;
    vertexOutputs.vTempNorm = 0.0;
    vertexOutputs.vSalNorm = 0.0;
    vertexOutputs.vAlive = 0.0;
    return vertexOutputs;
  }
  dirPx = dirPx / dirLen;
  let perpPx = vec2<f32>(-dirPx.y, dirPx.x);

  // Taper width from crisp head to delicate tail, scaled by speed & depth
  let headTaper = smoothstep(0.0, 0.14, trailFrac);
  let tailTaper = pow(max(0.0, 1.0 - trailFrac / max(0.25, uniforms.ribbonStyle.w)), 0.75);
  let speedBoost = 0.65 + 0.85 * sqrt(clamp(cur.z, 0.0, 1.0));
  let depthWidth = select(1.0, 0.88, isDeep);
  let halfWidthPx = uniforms.ribbonStyle.z * speedBoost * depthWidth * (0.35 + 0.65 * headTaper) * tailTaper;

  let offsetNdc = (perpPx * side * halfWidthPx * 2.0) / vp;
  vertexOutputs.position = vec4<f32>(
    clipCur.x + offsetNdc.x * clipCur.w,
    clipCur.y + offsetNdc.y * clipCur.w,
    clipCur.z,
    clipCur.w,
  );

  let packedTS = cur.w;
  let tempNorm = floor(packedTS) * (1.0 / 255.0);
  let salNorm = fract(packedTS);

  vertexOutputs.vSide = side;
  vertexOutputs.vTrailFrac = trailFrac;
  vertexOutputs.vSpeedNorm = cur.z;
  vertexOutputs.vDepthFlag = pMeta.z;
  vertexOutputs.vTempNorm = clamp(tempNorm, 0.0, 1.0);
  vertexOutputs.vSalNorm = clamp(salNorm, 0.0, 1.0);
  vertexOutputs.vAlive = lifeFade;
}
`;
}

export const GMOC_RIBBON_VERTEX_WGSL = buildGmocRibbonVertexWgsl();

export const GMOC_RIBBON_FRAGMENT_WGSL = /* wgsl */ `
varying vSide : f32;
varying vTrailFrac : f32;
varying vSpeedNorm : f32;
varying vDepthFlag : f32;
varying vTempNorm : f32;
varying vSalNorm : f32;
varying vAlive : f32;

// x: colorMode (0=depth, 1=amoc, 2=temp, 3=salinity, 4=speed), y: opacity, z: trailLengthScale, w: dualDepth
uniform paletteParams : vec4<f32>;

fn paletteTemperature(t : f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.15, 0.42, 0.92); // polar blue
  let c1 = vec3<f32>(0.12, 0.80, 0.88); // subpolar cyan
  let c2 = vec3<f32>(0.96, 0.88, 0.46); // subtropical gold
  let c3 = vec3<f32>(0.98, 0.44, 0.18); // tropical coral-orange
  if (t < 0.35) { return mix(c0, c1, t / 0.35); }
  if (t < 0.68) { return mix(c1, c2, (t - 0.35) / 0.33); }
  return mix(c2, c3, (t - 0.68) / 0.32);
}

fn paletteSalinity(s : f32) -> vec3<f32> {
  let c0 = vec3<f32>(0.14, 0.56, 0.82); // fresh Pacific teal-blue
  let c1 = vec3<f32>(0.42, 0.86, 0.78); // intermediate seafoam
  let c2 = vec3<f32>(0.95, 0.78, 0.38); // salty subtropical amber
  let c3 = vec3<f32>(0.96, 0.38, 0.52); // hypersaline Atlantic rose
  if (s < 0.4) { return mix(c0, c1, s / 0.4); }
  if (s < 0.75) { return mix(c1, c2, (s - 0.4) / 0.35); }
  return mix(c2, c3, (s - 0.75) / 0.25);
}

fn paletteSpeed(v : f32) -> vec3<f32> {
  let sv = sqrt(clamp(v, 0.0, 1.0));
  let c0 = vec3<f32>(0.14, 0.36, 0.72);
  let c1 = vec3<f32>(0.18, 0.82, 0.94);
  let c2 = vec3<f32>(0.98, 0.96, 0.84);
  if (sv < 0.55) { return mix(c0, c1, sv / 0.55); }
  return mix(c1, c2, (sv - 0.55) / 0.45);
}

@fragment
fn main(input : FragmentInputs) -> FragmentOutputs {
  if (input.vAlive <= 0.01) { discard; }

  let edgeDist = abs(input.vSide);
  let edgeAA = 1.0 - smoothstep(0.55, 1.0, edgeDist);
  let normTrail = clamp(input.vTrailFrac / max(0.25, uniforms.paletteParams.z), 0.0, 1.0);
  let headGlow = exp(-normTrail * 5.0);
  let tailFade = pow(max(0.0, 1.0 - normTrail), 1.35);

  let mode = i32(round(uniforms.paletteParams.x));
  let isDeep = input.vDepthFlag > 0.5;
  let spd = clamp(input.vSpeedNorm, 0.0, 1.0);

  var rgb : vec3<f32>;
  if (mode == 0) {
    // NASA Perpetual Ocean 2 Beauty palette: luminous ice-white surface jets, glowing cyan-cobalt deep currents
    if (isDeep) {
      rgb = mix(vec3<f32>(0.10, 0.52, 0.92), vec3<f32>(0.36, 0.90, 1.00), sqrt(spd));
    } else {
      rgb = mix(vec3<f32>(0.68, 0.86, 0.98), vec3<f32>(1.00, 0.98, 0.94), sqrt(spd));
    }
  } else if (mode == 1) {
    // AMOC Warm/Cold palette: warm amber-coral surface conveyor over deep electric-cyan NADW
    if (isDeep) {
      rgb = mix(vec3<f32>(0.08, 0.48, 0.95), vec3<f32>(0.24, 0.92, 1.00), sqrt(spd));
    } else {
      rgb = mix(vec3<f32>(0.96, 0.52, 0.22), vec3<f32>(1.00, 0.88, 0.48), sqrt(spd));
    }
  } else if (mode == 2) {
    rgb = paletteTemperature(input.vTempNorm);
  } else if (mode == 3) {
    rgb = paletteSalinity(input.vSalNorm);
  } else {
    rgb = paletteSpeed(spd);
  }

  // Subtle luminous head highlight
  rgb = mix(rgb, vec3<f32>(1.0, 1.0, 1.0), headGlow * 0.35);

  let speedAlpha = 0.42 + 0.58 * sqrt(spd);
  let depthAlpha = select(1.0, 0.84, isDeep);
  let alpha = clamp(edgeAA * tailFade * input.vAlive * speedAlpha * depthAlpha * uniforms.paletteParams.y, 0.0, 0.96);
  if (alpha < 0.015) { discard; }

  fragmentOutputs.color = vec4<f32>(rgb, alpha);
}
`;
