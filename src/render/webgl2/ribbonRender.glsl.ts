/**
 * WebGL2 single-draw-call instanced 3D ECEF ribbon shaders reading the 1-row ring-buffer
 * texture (`trailRingTex`) via `texelFetch` (with exact `gl_InstanceID`).
 */

import { IDENTITY_PANINI_VERTEX_GLSL } from "../backendContract.js";

export function buildGmocRibbonVertexGlsl(paniniVertexGlsl: string = IDENTITY_PANINI_VERTEX_GLSL): string {
  return /* glsl */ `
precision highp float;
precision highp sampler2D;

attribute vec3 position;

varying float vSide;
varying float vTrailFrac;
varying float vSpeedNorm;
varying float vDepthFlag;
varying float vTempNorm;
varying float vSalNorm;
varying float vAlive;

uniform sampler2D trailRingTex;
uniform mat4 viewProjRTE;
uniform vec4 fossPaniniShape;
uniform vec4 fossPaniniPlane;
uniform vec3 camEcefHi;
uniform vec3 camEcefLo;
// x: trailLen (K), y: headIdx, z: shallowAltOffsetM, w: deepAltOffsetM
uniform vec4 ribbonGeom;
// x: viewportWidthPx, y: viewportHeightPx, z: baseWidthPx, w: trailLengthScale
uniform vec4 ribbonStyle;
// x: rowWidth, y: numBands, z: dualDepth, w: frameCounter
uniform vec4 ringLayout;

const float WGS84_A = 6378137.0;
const float WGS84_E2 = 0.00669437999;

${paniniVertexGlsl}

float hash11(float p) {
  vec3 p3 = fract(vec3(p) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

vec4 fetchRing(int px, int band, int ringSlot, int numBands) {
  int y = ringSlot * numBands + band;
  #ifdef WEBGL2
    return texelFetch(trailRingTex, ivec2(px, y), 0);
  #else
    float u = (float(px) + 0.5) / ringLayout.x;
    float v = (float(y) + 0.5) / (ringLayout.y * ribbonGeom.x);
    return texture2D(trailRingTex, vec2(u, v));
  #endif
}

vec3 geodeticToEcefRel(float lonRad, float latRad, float altM) {
  float sinLat = sin(latRad);
  float cosLat = cos(latRad);
  float sinLon = sin(lonRad);
  float cosLon = cos(lonRad);
  float n = WGS84_A / sqrt(max(0.5, 1.0 - WGS84_E2 * sinLat * sinLat));
  float x = (n + altM) * cosLat * cosLon;
  float y = (n + altM) * cosLat * sinLon;
  float z = (n * (1.0 - WGS84_E2) + altM) * sinLat;
  return (vec3(x, y, z) - camEcefHi) - camEcefLo;
}

void main(void) {
  int pIdx = gl_InstanceID;
  int rowWidth = int(ringLayout.x + 0.5);
  int numBands = int(ringLayout.y + 0.5);
  int K = int(ribbonGeom.x + 0.5);
  int headIdx = int(ribbonGeom.y + 0.5);

  int px = pIdx - (pIdx / rowWidth) * rowWidth;
  int band = pIdx / rowWidth;

  int stepRaw = int(position.x + 0.5);
  float side = position.y;
  int maxStep = max(1, K - 1);
  float trailFrac = float(stepRaw) / float(maxStep);

  bool isDeep = (ringLayout.z > 0.5) && ((pIdx & 1) == 1);
  float depthFlag = isDeep ? 1.0 : 0.0;

  // Deterministic smooth lifetime fade matching advectRow.glsl
  float fIdx = float(pIdx);
  float maxAge = 60.0 + floor(hash11(fIdx * 0.731 + 17.0) * 90.0);
  float ageOffset = floor(hash11(fIdx * 1.193 + 53.0) * maxAge);
  float age = mod(ringLayout.w + ageOffset, maxAge);
  float lifeFrac = clamp(age / maxAge, 0.0, 1.0);
  float lifeFade = smoothstep(0.0, 0.14, lifeFrac) * (1.0 - smoothstep(0.84, 1.0, lifeFrac));

  // Walk from head to stepRaw (<= 12 cached fetches) to break cleanly on any respawn birth (w < 0) or antimeridian wrap
  bool collapsed = (trailFrac > clamp(ribbonStyle.w, 0.25, 1.0));
  vec4 headSample = fetchRing(px, band, headIdx, numBands);
  if (headSample.z <= 0.0) collapsed = true;

  vec4 cur = headSample;
  vec4 prev = headSample;
  int validStep = stepRaw;
  if (!collapsed) {
    vec4 walkerPrev = headSample;
    for (int s = 1; s < 16; s++) {
      if (s > stepRaw) break;
      // If walkerPrev was marked as a respawn birth (w < 0), older ring slots belong to the previous trajectory -> break!
      if (walkerPrev.w < 0.0) {
        collapsed = true;
        break;
      }
      int slot = headIdx - s;
      if (slot < 0) slot += K;
      vec4 sampleS = fetchRing(px, band, slot, numBands);
      if (
        sampleS.z <= 0.0 ||
        abs(sampleS.x - walkerPrev.x) > 0.35 ||
        abs(sampleS.y - walkerPrev.y) > 0.22
      ) {
        collapsed = true;
        break;
      }
      prev = walkerPrev;
      cur = sampleS;
      walkerPrev = sampleS;
      validStep = s;
    }
  }

  if (collapsed) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vSide = side;
    vTrailFrac = trailFrac;
    vSpeedNorm = 0.0;
    vDepthFlag = depthFlag;
    vTempNorm = 0.0;
    vSalNorm = 0.0;
    vAlive = 0.0;
    return;
  }

  int nextStep = min(maxStep, validStep + 1);
  int nextSlot = headIdx - nextStep;
  if (nextSlot < 0) nextSlot += K;
  vec4 next = fetchRing(px, band, nextSlot, numBands);
  if (cur.w < 0.0 || next.z <= 0.0 || abs(next.x - cur.x) > 0.35 || abs(next.y - cur.y) > 0.22) {
    next = cur;
  }

  float altM = isDeep ? ribbonGeom.w : ribbonGeom.z;
  vec3 pCur = geodeticToEcefRel(cur.x, cur.y, altM);
  vec3 pPrev = geodeticToEcefRel(prev.x, prev.y, altM);
  vec3 pNext = geodeticToEcefRel(next.x, next.y, altM);

  vec4 clipCur = fossPanini(viewProjRTE * vec4(pCur, 1.0), fossPaniniShape, fossPaniniPlane);
  vec4 clipPrev = fossPanini(viewProjRTE * vec4(pPrev, 1.0), fossPaniniShape, fossPaniniPlane);
  vec4 clipNext = fossPanini(viewProjRTE * vec4(pNext, 1.0), fossPaniniShape, fossPaniniPlane);

  if (clipCur.w <= 0.001) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vAlive = 0.0;
    return;
  }

  vec2 ndcCur = clipCur.xy / clipCur.w;
  vec2 ndcPrev = clipPrev.xy / max(0.001, clipPrev.w);
  vec2 ndcNext = clipNext.xy / max(0.001, clipNext.w);

  vec2 vp = max(vec2(1.0), ribbonStyle.xy);
  vec2 dirPx = (ndcPrev - ndcNext) * vp * 0.5;
  float dirLen = length(dirPx);
  if (dirLen < 0.05) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vAlive = 0.0;
    return;
  }
  dirPx /= dirLen;
  vec2 perpPx = vec2(-dirPx.y, dirPx.x);

  float headTaper = smoothstep(0.0, 0.14, trailFrac);
  float tailTaper = pow(max(0.0, 1.0 - trailFrac / max(0.25, ribbonStyle.w)), 0.75);
  float speedBoost = 0.65 + 0.85 * sqrt(clamp(cur.z, 0.0, 1.0));
  float depthWidth = isDeep ? 0.88 : 1.0;
  float halfWidthPx = ribbonStyle.z * speedBoost * depthWidth * (0.35 + 0.65 * headTaper) * tailTaper;

  vec2 offsetNdc = (perpPx * side * halfWidthPx * 2.0) / vp;
  gl_Position = vec4(
    clipCur.x + offsetNdc.x * clipCur.w,
    clipCur.y + offsetNdc.y * clipCur.w,
    clipCur.z,
    clipCur.w
  );

  float packedTS = max(0.0, abs(cur.w) - 1.0);
  vSide = side;
  vTrailFrac = trailFrac;
  vSpeedNorm = cur.z;
  vDepthFlag = depthFlag;
  vTempNorm = clamp(floor(packedTS) * (1.0 / 255.0), 0.0, 1.0);
  vSalNorm = clamp(fract(packedTS), 0.0, 1.0);
  vAlive = lifeFade;
}
`;
}

export const GMOC_RIBBON_VERTEX_GLSL = buildGmocRibbonVertexGlsl();

export const GMOC_RIBBON_FRAGMENT_GLSL = /* glsl */ `
precision highp float;

varying float vSide;
varying float vTrailFrac;
varying float vSpeedNorm;
varying float vDepthFlag;
varying float vTempNorm;
varying float vSalNorm;
varying float vAlive;

uniform vec4 paletteParams;

vec3 paletteTemperature(float t) {
  vec3 c0 = vec3(0.15, 0.42, 0.92);
  vec3 c1 = vec3(0.12, 0.80, 0.88);
  vec3 c2 = vec3(0.96, 0.88, 0.46);
  vec3 c3 = vec3(0.98, 0.44, 0.18);
  if (t < 0.35) return mix(c0, c1, t / 0.35);
  if (t < 0.68) return mix(c1, c2, (t - 0.35) / 0.33);
  return mix(c2, c3, (t - 0.68) / 0.32);
}

vec3 paletteSalinity(float s) {
  vec3 c0 = vec3(0.14, 0.56, 0.82);
  vec3 c1 = vec3(0.42, 0.86, 0.78);
  vec3 c2 = vec3(0.95, 0.78, 0.38);
  vec3 c3 = vec3(0.96, 0.38, 0.52);
  if (s < 0.4) return mix(c0, c1, s / 0.4);
  if (s < 0.75) return mix(c1, c2, (s - 0.4) / 0.35);
  return mix(c2, c3, (s - 0.75) / 0.25);
}

vec3 paletteSpeed(float v) {
  float sv = sqrt(clamp(v, 0.0, 1.0));
  vec3 c0 = vec3(0.14, 0.36, 0.72);
  vec3 c1 = vec3(0.18, 0.82, 0.94);
  vec3 c2 = vec3(0.98, 0.96, 0.84);
  if (sv < 0.55) return mix(c0, c1, sv / 0.55);
  return mix(c1, c2, (sv - 0.55) / 0.45);
}

void main(void) {
  if (vAlive <= 0.01) discard;

  float edgeDist = abs(vSide);
  float edgeAA = 1.0 - smoothstep(0.55, 1.0, edgeDist);
  float normTrail = clamp(vTrailFrac / max(0.25, paletteParams.z), 0.0, 1.0);
  float headGlow = exp(-normTrail * 5.0);
  float tailFade = pow(max(0.0, 1.0 - normTrail), 1.35);

  int mode = int(paletteParams.x + 0.5);
  bool isDeep = vDepthFlag > 0.5;
  float spd = clamp(vSpeedNorm, 0.0, 1.0);

  vec3 rgb;
  if (mode == 0) {
    rgb = isDeep
      ? mix(vec3(0.10, 0.52, 0.92), vec3(0.36, 0.90, 1.00), sqrt(spd))
      : mix(vec3(0.68, 0.86, 0.98), vec3(1.00, 0.98, 0.94), sqrt(spd));
  } else if (mode == 1) {
    rgb = isDeep
      ? mix(vec3(0.08, 0.48, 0.95), vec3(0.24, 0.92, 1.00), sqrt(spd))
      : mix(vec3(0.96, 0.52, 0.22), vec3(1.00, 0.88, 0.48), sqrt(spd));
  } else if (mode == 2) {
    rgb = paletteTemperature(vTempNorm);
  } else if (mode == 3) {
    rgb = paletteSalinity(vSalNorm);
  } else {
    rgb = paletteSpeed(spd);
  }

  rgb = mix(rgb, vec3(1.0), headGlow * 0.35);
  float speedAlpha = 0.42 + 0.58 * sqrt(spd);
  float depthAlpha = isDeep ? 0.84 : 1.0;
  float alpha = clamp(edgeAA * tailFade * vAlive * speedAlpha * depthAlpha * paletteParams.y, 0.0, 0.96);
  if (alpha < 0.015) discard;

  gl_FragColor = vec4(rgb, alpha);
}
`;
