/**
 * WebGPU Compute Shader (`@workgroup_size(64)`) for GMOC ocean particle advection:
 * - O(1) GPU Page Table + Aproned Tile Atlas bilinear sampling (`sampleOceanSlot`)
 * - Temporal interpolation between (t0, t1)
 * - Dual Depth (AMOC) dispatch: even particles -> shallow (<600m), odd -> deep (>=600m)
 * - RK2 Midpoint Spherical Integration
 * - Viewport-aware PCG importance spawning inside visible frustum cone (wet-cell probing)
 * - Ring-buffer trail history writing (`trailRing[pIdx * K + headIdx]`)
 */

export const GMOC_PARTICLE_COMPUTE_WGSL = /* wgsl */ `
struct SimParams {
  // x: particleCount, y: trailLen (K), z: headIdx, w: prevHeadIdx
  counts : vec4<f32>,
  // x: dtSim (seconds), y: timeFrac [0..1], z: dualDepth (0 or 1), w: frameSeed
  stepInfo : vec4<f32>,
  // x: shallowVMax, y: deepVMax, z: invAtlasSlots (1/16 or 1/8), w: resetAll (0 or 1)
  atlasInfo : vec4<f32>,
  // x: lonMinRad, y: lonMaxRad, z: latMinRad, w: latMaxRad
  spawnGeo : vec4<f32>,
  // xyz: visible centerDir unit vector, w: cos(coneHalfAngleRad)
  spawnCone : vec4<f32>,
  // x: globalWrap (0 or 1), y: advectScale, z: ageStep, w: reserved
  flags : vec4<f32>,
};

@group(0) @binding(0) var<uniform> params : SimParams;
@group(0) @binding(1) var<storage, read_write> particleMeta : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> trailRing : array<vec4<f32>>;
@group(0) @binding(3) var linearSampler : sampler;
@group(0) @binding(4) var nearestSampler : sampler;
@group(0) @binding(5) var atlasS0 : texture_2d<f32>;
@group(0) @binding(6) var pageTableS0 : texture_2d<f32>;
@group(0) @binding(7) var atlasS1 : texture_2d<f32>;
@group(0) @binding(8) var pageTableS1 : texture_2d<f32>;
@group(0) @binding(9) var atlasD0 : texture_2d<f32>;
@group(0) @binding(10) var pageTableD0 : texture_2d<f32>;
@group(0) @binding(11) var atlasD1 : texture_2d<f32>;
@group(0) @binding(12) var pageTableD1 : texture_2d<f32>;

const PI : f32 = 3.14159265359;
const TWO_PI : f32 = 6.28318530718;
const HALF_PI : f32 = 1.57079632679;
const INV_PI : f32 = 0.31830988618;
const INV_TWO_PI : f32 = 0.15915494309;
const R_EARTH : f32 = 6378137.0;

fn pcgHash(input : u32) -> u32 {
  var state = input * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(seed : u32) -> f32 {
  return f32(pcgHash(seed)) * (1.0 / 4294967296.0);
}

fn wrapLon(lon : f32) -> f32 {
  var x = lon;
  if (x > PI) { x -= TWO_PI; }
  if (x < -PI) { x += TWO_PI; }
  return x;
}

fn clampLat(lat : f32) -> f32 {
  return clamp(lat, -1.46, 1.46);
}

fn sampleOneSlot(
  lonRad : f32,
  latRad : f32,
  atlas : texture_2d<f32>,
  pageTable : texture_2d<f32>,
  vMax : f32,
  invAtlasSlots : f32,
) -> vec4<f32> {
  let gU = fract((lonRad + PI) * INV_TWO_PI);
  let gV = clamp((HALF_PI - latRad) * INV_PI, 0.0002, 0.9998);
  let pt = textureSampleLevel(pageTable, nearestSampler, vec2<f32>(gU, gV), 0.0);
  if (pt.a < 0.5) {
    return vec4<f32>(0.0, 0.0, 0.0, -1.0);
  }
  let slotX = round(pt.r * 255.0);
  let slotY = round(pt.g * 255.0);
  let zRes = round(pt.b * 255.0);
  let tilesY = exp2(zRes);
  let tilesX = 2.0 * tilesY;
  let fx = fract(gU * tilesX);
  let fy = fract(gV * tilesY);
  let localUV = (vec2<f32>(1.0) + vec2<f32>(fx, fy) * 62.0) * (1.0 / 64.0);
  let atlasUV = (vec2<f32>(slotX, slotY) + localUV) * invAtlasSlots;
  let dims = vec2<i32>(textureDimensions(atlas, 0));
  let nearestPx = clamp(vec2<i32>(floor(atlasUV * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
  let nearestRaw = textureLoad(atlas, nearestPx, 0);
  if (nearestRaw.a <= (0.5 / 255.0)) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  let raw = textureSampleLevel(atlas, linearSampler, atlasUV, 0.0);
  let useRaw = select(nearestRaw, raw, raw.a > nearestRaw.a * 0.75);
  let s = (useRaw.rg * 255.0 - vec2<f32>(128.0)) * (1.0 / 127.0);
  let vel = sign(s) * s * s * vMax;
  let salNorm = max(0.004, (useRaw.a * 255.0 - 1.0) * (1.0 / 254.0));
  return vec4<f32>(vel.x, vel.y, useRaw.b, salNorm);
}

fn sampleOcean(lonRad : f32, latRad : f32, isDeep : bool) -> vec4<f32> {
  let invSlots = params.atlasInfo.z;
  let fracT = params.stepInfo.y;
  var s0 : vec4<f32>;
  var s1 : vec4<f32>;
  if (isDeep) {
    s0 = sampleOneSlot(lonRad, latRad, atlasD0, pageTableD0, params.atlasInfo.y, invSlots);
    s1 = sampleOneSlot(lonRad, latRad, atlasD1, pageTableD1, params.atlasInfo.y, invSlots);
  } else {
    s0 = sampleOneSlot(lonRad, latRad, atlasS0, pageTableS0, params.atlasInfo.x, invSlots);
    s1 = sampleOneSlot(lonRad, latRad, atlasS1, pageTableS1, params.atlasInfo.x, invSlots);
  }
  if (s0.w < 0.0) { return s1; }
  if (s1.w < 0.0) { return s0; }
  if (s0.w <= 0.0 && s1.w <= 0.0) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
  if (s0.w <= 0.0) { return s1; }
  if (s1.w <= 0.0) { return s0; }
  return mix(s0, s1, fracT);
}

fn inVisibleCone(lonRad : f32, latRad : f32) -> bool {
  if (params.flags.x > 0.5) {
    return latRad >= params.spawnGeo.z && latRad <= params.spawnGeo.w;
  }
  let cl = cos(latRad);
  let p = vec3<f32>(cl * cos(lonRad), cl * sin(lonRad), sin(latRad));
  return dot(p, params.spawnCone.xyz) >= params.spawnCone.w;
}

fn packTempSal(tempNorm : f32, salNorm : f32) -> f32 {
  let tByte = floor(clamp(tempNorm, 0.0, 1.0) * 255.0);
  let sFrac = clamp(salNorm, 0.0, 0.996);
  return tByte + sFrac;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let pIdx = gid.x;
  let particleCount = u32(round(params.counts.x));
  if (pIdx >= particleCount) { return; }

  let K = max(2u, u32(round(params.counts.y)));
  let headIdx = u32(round(params.counts.z));
  let prevHeadIdx = u32(round(params.counts.w));
  let baseRing = pIdx * K;

  let isDeep = (params.stepInfo.z > 0.5) && ((pIdx & 1u) == 1u);
  let vMax = select(params.atlasInfo.x, params.atlasInfo.y, isDeep);

  var pMeta = particleMeta[pIdx];
  var age = pMeta.x;
  var maxAge = pMeta.y;
  var seed = u32(pMeta.w) + pIdx * 1664525u + u32(params.stepInfo.w) * 1013904223u;

  let prevSample = trailRing[baseRing + prevHeadIdx];
  var lon = prevSample.x;
  var lat = prevSample.y;
  var needsRespawn = (params.atlasInfo.w > 0.5) || (maxAge <= 0.0) || (age >= maxAge) || (prevSample.z < 0.0);

  if (!needsRespawn && !inVisibleCone(lon, lat)) {
    needsRespawn = true;
  }

  if (!needsRespawn) {
    // Deep AMOC flows (0.05..0.35 m/s) receive a 3.2x visual advection boost so their
    // cyan conveyor ribbons stretch cleanly underneath fast surface western boundary jets.
    let deepBoost = select(1.0, 3.2, isDeep);
    let dtSim = params.stepInfo.x * params.flags.y * deepBoost;
    let s1 = sampleOcean(lon, lat, isDeep);
    if (s1.w <= 0.0) {
      needsRespawn = true;
    } else {
      let spd1 = length(s1.xy);
      if (spd1 < 0.002) {
        needsRespawn = true;
      } else {
        // RK2 midpoint spherical integration
        let dLat1 = (s1.y / R_EARTH) * dtSim;
        let dLon1 = (s1.x / (R_EARTH * max(cos(lat), 0.087))) * dtSim;
        let midLon = wrapLon(lon + 0.5 * dLon1);
        let midLat = clampLat(lat + 0.5 * dLat1);
        let s2 = sampleOcean(midLon, midLat, isDeep);
        if (s2.w <= 0.0) {
          needsRespawn = true;
        } else {
          let lonNew = wrapLon(lon + (s2.x / (R_EARTH * max(cos(midLat), 0.087))) * dtSim);
          let latNew = clampLat(lat + (s2.y / R_EARTH) * dtSim);
          let sCheck = sampleOcean(lonNew, latNew, isDeep);
          if (sCheck.w <= 0.0) {
            needsRespawn = true;
          } else {
            let speedNorm = clamp(length(s2.xy) / max(0.05, vMax), 0.001, 1.0);
            let packedTS = packTempSal(s2.z, s2.w);
            trailRing[baseRing + headIdx] = vec4<f32>(lonNew, latNew, speedNorm, packedTS);
            pMeta.x = age + params.flags.z;
            pMeta.z = select(0.0, 1.0, isDeep);
            pMeta.w = f32((seed ^ (seed >> 13u)) & 0xFFFFFFu);
            particleMeta[pIdx] = pMeta;
            return;
          }
        }
      }
    }
  }

  // Viewport-aware importance respawn (probe up to 6 points inside visible bounds for wet ocean)
  var foundLon = 0.0;
  var foundLat = 0.0;
  var foundSample = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  var found = false;

  let sinLatMin = sin(params.spawnGeo.z);
  let sinLatMax = sin(params.spawnGeo.w);
  let lonMin = params.spawnGeo.x;
  let lonSpan = params.spawnGeo.y - params.spawnGeo.x;

  for (var attempt : u32 = 0u; attempt < 6u; attempt = attempt + 1u) {
    let u1 = rand01(seed + attempt * 37u + 1u);
    let u2 = rand01(seed + attempt * 37u + 17u);
    let candLon = wrapLon(lonMin + u1 * lonSpan);
    // Area-preserving latitude sampling on sphere
    let candLat = clampLat(asin(clamp(mix(sinLatMin, sinLatMax, u2), -0.994, 0.994)));
    let probe = sampleOcean(candLon, candLat, isDeep);
    if (probe.w > 0.0 && length(probe.xy) >= 0.002) {
      foundLon = candLon;
      foundLat = candLat;
      foundSample = probe;
      found = true;
      break;
    }
  }

  let newMaxAge = 55.0 + rand01(seed + 997u) * 95.0;
  // Stagger initial age on full reset so trails do not synchronize respawns
  let newAge = select(0.0, rand01(seed + 541u) * newMaxAge * 0.75, params.atlasInfo.w > 0.5);

  if (found) {
    let speedNorm = clamp(length(foundSample.xy) / max(0.05, vMax), 0.001, 1.0);
    let packedTS = packTempSal(foundSample.z, foundSample.w);
    let collapsed = vec4<f32>(foundLon, foundLat, speedNorm, packedTS);
    for (var k : u32 = 0u; k < K; k = k + 1u) {
      trailRing[baseRing + k] = collapsed;
    }
    particleMeta[pIdx] = vec4<f32>(newAge, newMaxAge, select(0.0, 1.0, isDeep), f32((seed + 131u) & 0xFFFFFFu));
  } else {
    // No wet tile ready yet -> park particle hidden (speedNorm = -1)
    let hidden = vec4<f32>(foundLon, foundLat, -1.0, 0.0);
    for (var k : u32 = 0u; k < K; k = k + 1u) {
      trailRing[baseRing + k] = hidden;
    }
    particleMeta[pIdx] = vec4<f32>(newMaxAge, newMaxAge, select(0.0, 1.0, isDeep), f32((seed + 257u) & 0xFFFFFFu));
  }
}
`;
