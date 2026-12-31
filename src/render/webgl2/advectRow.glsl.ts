/**
 * WebGL2 1-Row Ring-Buffer RTT advection + blit shaders (GLSL, upgraded to ES 3.00 by Babylon).
 *
 * Feedback-loop-safe 2-micro-draw pattern:
 *   Pass 1a (`GMOC_ADVECT_FRAGMENT_GLSL`): reads `prevHeadTex` (rowWidth x numBands),
 *     runs O(1) Page Table + Atlas RK2 advection + viewport-aware respawn, writes `nextHeadTex`.
 *   Pass 1b (`GMOC_BLIT_FRAGMENT_GLSL`): copies `nextHeadTex` into ONLY the active `headIdx`
 *     row band of `trailRingTex` using `gl.scissor` / `gl.viewport` (O(N) bandwidth, 0 feedback loop).
 */

export const GMOC_FULLSCREEN_VERTEX_GLSL = /* glsl */ `
precision highp float;
attribute vec2 position;
varying vec2 vUV;
void main(void) {
  vUV = position * 0.5 + 0.5;
  gl_Position = vec4(position, 0.0, 1.0);
}
`;

export const GMOC_ADVECT_FRAGMENT_GLSL = /* glsl */ `
precision highp float;
precision highp sampler2D;

varying vec2 vUV;

uniform sampler2D prevHeadTex;
uniform sampler2D atlasS0;
uniform sampler2D pageTableS0;
uniform sampler2D atlasS1;
uniform sampler2D pageTableS1;
uniform sampler2D atlasD0;
uniform sampler2D pageTableD0;
uniform sampler2D atlasD1;
uniform sampler2D pageTableD1;

// x: rowWidth, y: numBands, z: particleCount, w: frameCounter
uniform vec4 uGrid;
// x: dtSim, y: timeFrac, z: dualDepth, w: resetAll
uniform vec4 uStep;
// x: shallowVMax, y: deepVMax, z: invAtlasSlots, w: advectScale
uniform vec4 uAtlas;
// x: lonMinRad, y: lonMaxRad, z: latMinRad, w: latMaxRad
uniform vec4 uSpawnGeo;
// xyz: visible centerDir, w: cosConeHalfAngle
uniform vec4 uSpawnCone;
// x: globalWrap, y: advectActive, z: 0, w: 0
uniform vec4 uFlags;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;
const float HALF_PI = 1.57079632679;
const float INV_PI = 0.31830988618;
const float INV_TWO_PI = 0.15915494309;
const float R_EARTH = 6378137.0;

float hash11(float p) {
  vec3 p3 = fract(vec3(p) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float wrapLon(float lon) {
  if (lon > PI) lon -= TWO_PI;
  if (lon < -PI) lon += TWO_PI;
  return lon;
}

float clampLat(float lat) {
  return clamp(lat, -1.46, 1.46);
}

// Sample one (atlas, pageTable) pair with explicit LOD 0 (no cross-particle quad derivatives)
// and an exact nearest-texel land mask check so bilinear filtering never bleeds wet alpha onto land.
#define SAMPLE_SLOT_MACRO(LON_RAD, LAT_RAD, ATLAS_TEX, PT_TEX, VMAX, INV_SLOTS, OUT_VEC) \
{ \
  float _gU = fract(((LON_RAD) + PI) * INV_TWO_PI); \
  float _gV = clamp((HALF_PI - (LAT_RAD)) * INV_PI, 0.0002, 0.9998); \
  vec4 _pt = textureLod(PT_TEX, vec2(_gU, _gV), 0.0); \
  if (_pt.a < 0.5) { \
    OUT_VEC = vec4(0.0, 0.0, 0.0, -1.0); \
  } else { \
    float _slotX = floor(_pt.r * 255.0 + 0.5); \
    float _slotY = floor(_pt.g * 255.0 + 0.5); \
    float _zRes = floor(_pt.b * 255.0 + 0.5); \
    float _tilesY = exp2(_zRes); \
    float _tilesX = 2.0 * _tilesY; \
    float _fx = fract(_gU * _tilesX); \
    float _fy = fract(_gV * _tilesY); \
    vec2 _localUV = (vec2(1.0) + vec2(_fx, _fy) * 62.0) * (1.0 / 64.0); \
    vec2 _atlasUV = (vec2(_slotX, _slotY) + _localUV) * (INV_SLOTS); \
    ivec2 _atlasSize = textureSize(ATLAS_TEX, 0); \
    ivec2 _nearestPx = clamp(ivec2(floor(_atlasUV * vec2(_atlasSize))), ivec2(0), _atlasSize - ivec2(1)); \
    vec4 _nearestRaw = texelFetch(ATLAS_TEX, _nearestPx, 0); \
    if (_nearestRaw.a <= (0.5 / 255.0)) { \
      OUT_VEC = vec4(0.0, 0.0, 0.0, 0.0); \
    } else { \
      vec4 _raw = textureLod(ATLAS_TEX, _atlasUV, 0.0); \
      vec4 _use = (_raw.a > _nearestRaw.a * 0.75) ? _raw : _nearestRaw; \
      vec2 _s = (_use.rg * 255.0 - vec2(128.0)) * (1.0 / 127.0); \
      vec2 _vel = sign(_s) * _s * _s * (VMAX); \
      float _salNorm = max(0.004, (_use.a * 255.0 - 1.0) * (1.0 / 254.0)); \
      OUT_VEC = vec4(_vel.x, _vel.y, _use.b, _salNorm); \
    } \
  } \
}

vec4 sampleOcean(float lonRad, float latRad, bool isDeep) {
  float invSlots = uAtlas.z;
  float fracT = uStep.y;
  vec4 s0;
  vec4 s1;
  if (isDeep) {
    SAMPLE_SLOT_MACRO(lonRad, latRad, atlasD0, pageTableD0, uAtlas.y, invSlots, s0);
    SAMPLE_SLOT_MACRO(lonRad, latRad, atlasD1, pageTableD1, uAtlas.y, invSlots, s1);
  } else {
    SAMPLE_SLOT_MACRO(lonRad, latRad, atlasS0, pageTableS0, uAtlas.x, invSlots, s0);
    SAMPLE_SLOT_MACRO(lonRad, latRad, atlasS1, pageTableS1, uAtlas.x, invSlots, s1);
  }
  if (s0.w < 0.0) return s1;
  if (s1.w < 0.0) return s0;
  if (s0.w <= 0.0 && s1.w <= 0.0) return vec4(0.0, 0.0, 0.0, 0.0);
  if (s0.w <= 0.0) return s1;
  if (s1.w <= 0.0) return s0;
  return mix(s0, s1, fracT);
}

bool inVisibleCone(float lonRad, float latRad) {
  if (uFlags.x > 0.5) {
    return latRad >= uSpawnGeo.z && latRad <= uSpawnGeo.w;
  }
  float cl = cos(latRad);
  vec3 p = vec3(cl * cos(lonRad), cl * sin(lonRad), sin(latRad));
  return dot(p, uSpawnCone.xyz) >= uSpawnCone.w;
}

float packTempSal(float tempNorm, float salNorm) {
  float tByte = floor(clamp(tempNorm, 0.0, 1.0) * 255.0);
  float sFrac = clamp(salNorm, 0.0, 0.996);
  // Add +1.0 so packed values are strictly >= 1.0; negative values mark exact respawn births.
  return 1.0 + tByte + sFrac;
}

void main(void) {
  float px = floor(vUV.x * uGrid.x);
  float py = floor(vUV.y * uGrid.y);
  float pIdx = py * uGrid.x + px;
  if (pIdx >= uGrid.z) {
    gl_FragColor = vec4(0.0, 0.0, -1.0, 0.0);
    return;
  }

  bool isDeep = (uStep.z > 0.5) && (mod(pIdx, 2.0) > 0.5);
  float vMax = isDeep ? uAtlas.y : uAtlas.x;
  vec4 prev = texture2D(prevHeadTex, vUV);

  float maxAge = 60.0 + floor(hash11(pIdx * 0.731 + 17.0) * 90.0);
  float ageOffset = floor(hash11(pIdx * 1.193 + 53.0) * maxAge);
  float age = mod(uGrid.w + ageOffset, maxAge);

  bool needsRespawn = (uStep.w > 0.5) || (prev.z <= 0.0) || (age < 0.5) || !inVisibleCone(prev.x, prev.y);

  if (!needsRespawn) {
    float deepBoost = isDeep ? 3.2 : 1.0;
    float dtSim = uStep.x * uAtlas.w * deepBoost;
    vec4 s1 = sampleOcean(prev.x, prev.y, isDeep);
    if (s1.w > 0.0 && length(s1.xy) >= 0.002) {
      float dLat1 = (s1.y / R_EARTH) * dtSim;
      float dLon1 = (s1.x / (R_EARTH * max(cos(prev.y), 0.087))) * dtSim;
      float midLon = wrapLon(prev.x + 0.5 * dLon1);
      float midLat = clampLat(prev.y + 0.5 * dLat1);
      vec4 s2 = sampleOcean(midLon, midLat, isDeep);
      if (s2.w > 0.0) {
        float lonNew = wrapLon(prev.x + (s2.x / (R_EARTH * max(cos(midLat), 0.087))) * dtSim);
        float latNew = clampLat(prev.y + (s2.y / R_EARTH) * dtSim);
        vec4 sCheck = sampleOcean(lonNew, latNew, isDeep);
        if (sCheck.w > 0.0) {
          float speedNorm = clamp(length(s2.xy) / max(0.05, vMax), 0.001, 1.0);
          gl_FragColor = vec4(lonNew, latNew, speedNorm, packTempSal(s2.z, s2.w));
          return;
        }
      }
    }
  }

  // Viewport-aware wet-ocean respawn (up to 6 probes)
  float sinLatMin = sin(uSpawnGeo.z);
  float sinLatMax = sin(uSpawnGeo.w);
  float lonMin = uSpawnGeo.x;
  float lonSpan = uSpawnGeo.y - uSpawnGeo.x;
  float seedBase = pIdx * 0.371 + uGrid.w * 1.913;

  for (int attempt = 0; attempt < 6; attempt++) {
    float fa = float(attempt);
    float u1 = hash11(seedBase + fa * 13.7 + 1.0);
    float u2 = hash11(seedBase + fa * 29.3 + 7.0);
    float candLon = wrapLon(lonMin + u1 * lonSpan);
    float candLat = clampLat(asin(clamp(mix(sinLatMin, sinLatMax, u2), -0.994, 0.994)));
    vec4 probe = sampleOcean(candLon, candLat, isDeep);
    if (probe.w > 0.0 && length(probe.xy) >= 0.002) {
      float speedNorm = clamp(length(probe.xy) / max(0.05, vMax), 0.001, 1.0);
      // Negative w marks this exact frame as a respawn birth so older ring slots never connect across it!
      gl_FragColor = vec4(candLon, candLat, speedNorm, -packTempSal(probe.z, probe.w));
      return;
    }
  }

  gl_FragColor = vec4(0.0, 0.0, -1.0, 0.0);
}
`;

export const GMOC_BLIT_FRAGMENT_GLSL = /* glsl */ `
precision highp float;
precision highp sampler2D;
varying vec2 vUV;
uniform sampler2D srcTex;
void main(void) {
  gl_FragColor = texture2D(srcTex, vUV);
}
`;
