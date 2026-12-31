/**
 * Frustum-only JIT tile streaming planner for the equirectangular GMOC quadtree.
 *
 * Key invariants:
 * - Always pins LOD 0 (2 x 1 tiles = ~10 KB) so particles never sample missing data.
 * - Computes target zoom from CSS screen-space angular coverage (high-DPR neutral).
 * - Intersects camera frustum + horizon sphere with tile bounding patches on WGS84,
 *   culling back-facing hemispheres and off-screen ocean basins (e.g. 0 Pacific LOD 2-3
 *   tiles when zoomed into the Gulf Stream / North Atlantic).
 * - Center-first prioritization: distanceToScreenCenter + zoomDeficit + active timestep.
 * - Fast-turn hold-back: suppresses non-root requests when camera angular velocity
 *   exceeds threshold (matching T5 in optimization-backlog.md).
 */

import {
  tileGeoBounds,
  tilesXForZoom,
  tilesYForZoom,
  type TileCoord,
} from "../format/morton.js";

const DEG_TO_RAD = Math.PI / 180;
const EARTH_RADIUS_M = 6_378_137.0;

export interface Vec3Like {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface FrustumCameraSnapshot {
  /** Camera position in ECEF meters. */
  readonly eyeEcef: Vec3Like;
  /** Unit forward direction in ECEF. */
  readonly forwardEcef: Vec3Like;
  /** Column-major camera-relative ECEF to clip matrix, including off-axis projection. */
  readonly viewProjectionRTE?: ArrayLike<number>;
  /** Vertical field of view in radians. */
  readonly fovYRad: number;
  /** Viewport width in CSS pixels (devicePixelRatio-independent). */
  readonly viewportWidthCss: number;
  /** Viewport height in CSS pixels (devicePixelRatio-independent). */
  readonly viewportHeightCss: number;
  /** Optional angular turn velocity in rad/s (triggers fast-turn holdback if above threshold). */
  readonly angularVelocityRadPerSec?: number;
}

export interface FrustumPlanOptions {
  readonly maxZoom: number;
  readonly activeTimesteps: readonly number[];
  readonly prefetchTimestep?: number | null;
  /** Target CSS pixels per interior velocity cell (default 8.5, or 527 px per tile). */
  readonly targetCssPixelsPerCell?: number;
  /** Hold back z > 0 requests while camera angular velocity exceeds this (rad/s, default 1.2). */
  readonly fastTurnHoldbackRadPerSec?: number;
  /** Maximum non-root tiles returned per timestep to bound VRAM and bandwidth. */
  readonly maxVisibleTilesPerTimestep?: number;
}

export interface PlannedTileRequest extends TileCoord {
  readonly t: number;
  readonly priority: number;
  readonly pinned: boolean;
  readonly screenCenterAngleRad: number;
}

export interface VisibleGeoBounds {
  readonly lonMinRad: number;
  readonly lonMaxRad: number;
  readonly latMinRad: number;
  readonly latMaxRad: number;
  /** Full-globe flag when camera sees > 220 deg of longitude or near poles. */
  readonly globalWrap: boolean;
  /** Unit vector on sphere toward the visible center (camera look-at subpoint). */
  readonly centerDir: readonly [number, number, number];
  /** Half-angle cone on unit sphere (radians) enclosing the visible globe cap. */
  readonly coneHalfAngleRad: number;
}

export interface FrustumPlanResult {
  readonly requests: readonly PlannedTileRequest[];
  readonly visibleTiles: readonly TileCoord[];
  readonly maxSelectedZoom: number;
  readonly heldBackByFastTurn: boolean;
  readonly visibleBounds: VisibleGeoBounds;
}

function normalize3(x: number, y: number, z: number): [number, number, number] {
  const len = Math.hypot(x, y, z);
  if (len <= 1e-12) return [1, 0, 0];
  return [x / len, y / len, z / len];
}

function dot3(ax: number, ay: number, az: number, bx: number, by: number, bz: number): number {
  return ax * bx + ay * by + az * bz;
}

function lonLatDegToUnitEcef(lonDeg: number, latDeg: number): [number, number, number] {
  const lat = latDeg * DEG_TO_RAD;
  const lon = lonDeg * DEG_TO_RAD;
  const cosLat = Math.cos(lat);
  return [cosLat * Math.cos(lon), cosLat * Math.sin(lon), Math.sin(lat)];
}

/**
 * Compute visible unit-sphere cap + geographic bounds for viewport-aware particle spawning.
 */
export function computeVisibleGeoBounds(camera: FrustumCameraSnapshot): VisibleGeoBounds {
  const eyeDist = Math.hypot(camera.eyeEcef.x, camera.eyeEcef.y, camera.eyeEcef.z);
  const eyeDir = normalize3(camera.eyeEcef.x, camera.eyeEcef.y, camera.eyeEcef.z);
  const fwd = normalize3(camera.forwardEcef.x, camera.forwardEcef.y, camera.forwardEcef.z);

  const aspect = Math.max(0.25, Math.min(4.0, camera.viewportWidthCss / Math.max(1, camera.viewportHeightCss)));
  const halfFovY = Math.max(0.1, Math.min(Math.PI * 0.45, camera.fovYRad * 0.5));
  const halfFovDiag = Math.atan(Math.tan(halfFovY) * Math.hypot(1, aspect));

  // Intersect view ray with Earth sphere to locate view center on sphere.
  const b = dot3(camera.eyeEcef.x, camera.eyeEcef.y, camera.eyeEcef.z, fwd[0], fwd[1], fwd[2]);
  const c = eyeDist * eyeDist - EARTH_RADIUS_M * EARTH_RADIUS_M;
  const disc = b * b - c;
  let centerDir: [number, number, number];
  let centerDist = Math.max(1000, eyeDist - EARTH_RADIUS_M);
  if (disc >= 0) {
    const tHit = -b - Math.sqrt(disc);
    if (tHit > 0) {
      centerDist = tHit;
      centerDir = normalize3(
        camera.eyeEcef.x + fwd[0] * tHit,
        camera.eyeEcef.y + fwd[1] * tHit,
        camera.eyeEcef.z + fwd[2] * tHit,
      );
    } else {
      centerDir = eyeDir;
    }
  } else {
    // Looking near or past horizon: project closest point on ray onto Earth surface.
    const tClosest = Math.max(0, -b);
    centerDir = normalize3(
      camera.eyeEcef.x + fwd[0] * tClosest,
      camera.eyeEcef.y + fwd[1] * tClosest,
      camera.eyeEcef.z + fwd[2] * tClosest,
    );
  }

  // Horizon half-angle from center of Earth: cos(theta_h) = R / eyeDist
  const horizonHalfAngle = eyeDist > EARTH_RADIUS_M
    ? Math.acos(Math.min(1, EARTH_RADIUS_M / eyeDist))
    : 0.05;

  // Projected footprint angular radius on sphere surface from frustum diagonal + generous oblique margin
  const footprintRadiusM = centerDist * Math.tan(halfFovDiag);
  // In oblique views (tilted away from nadir), the far horizon stretches farther from centerDir than nadir projection.
  const nadirCos = Math.max(-1, Math.min(1, -dot3(eyeDir[0], eyeDir[1], eyeDir[2], fwd[0], fwd[1], fwd[2])));
  const obliqueFactor = Math.max(0, 1 - nadirCos);
  const frustumSurfaceAngle = Math.min(Math.PI, (footprintRadiusM / EARTH_RADIUS_M) * (1.35 + 1.15 * obliqueFactor));
  const coneHalfAngleRad = Math.min(horizonHalfAngle + 0.14, Math.max(0.03, frustumSurfaceAngle));

  const centerLat = Math.asin(Math.max(-1, Math.min(1, centerDir[2])));
  const centerLon = Math.atan2(centerDir[1], centerDir[0]);
  const latMinRad = Math.max(-Math.PI * 0.5, centerLat - coneHalfAngleRad);
  const latMaxRad = Math.min(Math.PI * 0.5, centerLat + coneHalfAngleRad);

  const cosLatMin = Math.cos(Math.min(Math.abs(latMinRad), Math.abs(latMaxRad)));
  const lonHalfSpan = cosLatMin > 0.15 ? coneHalfAngleRad / cosLatMin : Math.PI;
  const globalWrap = lonHalfSpan >= Math.PI * 0.65 || Math.abs(centerLat) + coneHalfAngleRad >= Math.PI * 0.48;

  return {
    lonMinRad: globalWrap ? -Math.PI : centerLon - lonHalfSpan,
    lonMaxRad: globalWrap ? Math.PI : centerLon + lonHalfSpan,
    latMinRad,
    latMaxRad,
    globalWrap,
    centerDir,
    coneHalfAngleRad,
  };
}

function clampAngleToLonRange(lonDeg: number, minLonDeg: number, maxLonDeg: number): number {
  const center = 0.5 * (minLonDeg + maxLonDeg);
  const halfSpan = 0.5 * (maxLonDeg - minLonDeg);
  let delta = ((lonDeg - center + 540) % 360) - 180;
  if (delta < -halfSpan) delta = -halfSpan;
  else if (delta > halfSpan) delta = halfSpan;
  return center + delta;
}

/**
 * Test the patch grid and camera subpoints against the horizon and viewport.
 * Hosts without a projection matrix fall back to the enclosing cone.
 */
function evaluateTileVisibility(
  z: number,
  x: number,
  y: number,
  camera: FrustumCameraSnapshot,
  eyeLonDeg: number,
  eyeLatDeg: number,
  lookLonDeg: number,
  lookLatDeg: number,
  eyeDir: readonly [number, number, number],
  fwd: readonly [number, number, number],
  horizonCos: number,
  halfFovDiag: number,
  focalCssPx: number,
): { visible: boolean; cssSizePx: number; screenCenterAngleRad: number } {
  const bounds = tileGeoBounds(z, x, y);
  const dLonRad = (bounds.lonMaxDeg - bounds.lonMinDeg) * DEG_TO_RAD;
  const dLatRad = (bounds.latMaxDeg - bounds.latMinDeg) * DEG_TO_RAD;

  // Closest point on this tile to the camera nadir subpoint (exact minimum horizon angle).
  const closestLonDeg = clampAngleToLonRange(eyeLonDeg, bounds.lonMinDeg, bounds.lonMaxDeg);
  const closestLatDeg = Math.max(bounds.latMinDeg, Math.min(bounds.latMaxDeg, eyeLatDeg));
  const closestUnit = lonLatDegToUnitEcef(closestLonDeg, closestLatDeg);

  // 1. Exact horizon check: if even the closest point on the tile is behind Earth's horizon, cull.
  const closestHorizonDot = dot3(closestUnit[0], closestUnit[1], closestUnit[2], eyeDir[0], eyeDir[1], eyeDir[2]);
  if (closestHorizonDot < horizonCos - 1e-4) {
    return { visible: false, cssSizePx: 0, screenCenterAngleRad: Math.PI };
  }

  // 2. Check if camera look-at subpoint falls directly inside this tile.
  const lookClosestLon = clampAngleToLonRange(lookLonDeg, bounds.lonMinDeg, bounds.lonMaxDeg);
  const lookClosestLat = Math.max(bounds.latMinDeg, Math.min(bounds.latMaxDeg, lookLatDeg));
  const lookInside =
    Math.abs(((lookLonDeg - lookClosestLon + 540) % 360) - 180) < 1e-5 &&
    Math.abs(lookLatDeg - lookClosestLat) < 1e-5;

  // Sample 9 points on the tile patch + closest point to camera + closest point to look-at center.
  const sampleLons = [bounds.lonMinDeg, bounds.lonCenterDeg, bounds.lonMaxDeg];
  const sampleLats = [bounds.latMinDeg, bounds.latCenterDeg, bounds.latMaxDeg];
  let bestAngle = Math.PI;
  let minDist = Infinity;
  let anyVisibleSample = false;

  const testPoint = (lonDeg: number, latDeg: number): void => {
    const u = lonLatDegToUnitEcef(lonDeg, latDeg);
    const hDot = dot3(u[0], u[1], u[2], eyeDir[0], eyeDir[1], eyeDir[2]);
    if (hDot < horizonCos - 1e-4) return;
    const vx = u[0] * EARTH_RADIUS_M - camera.eyeEcef.x;
    const vy = u[1] * EARTH_RADIUS_M - camera.eyeEcef.y;
    const vz = u[2] * EARTH_RADIUS_M - camera.eyeEcef.z;
    const m = camera.viewProjectionRTE;
    if (m) {
      const w = vx * m[3]! + vy * m[7]! + vz * m[11]! + m[15]!;
      if (w <= 0 || Math.abs(vx * m[0]! + vy * m[4]! + vz * m[8]! + m[12]!) > w
          || Math.abs(vx * m[1]! + vy * m[5]! + vz * m[9]! + m[13]!) > w) return;
    }
    const dist = Math.hypot(vx, vy, vz);
    const rDot = dist > 1e-6 ? dot3(vx, vy, vz, fwd[0], fwd[1], fwd[2]) / dist : 1;
    const angle = Math.acos(Math.max(-1, Math.min(1, rDot)));
    if (!m && angle > halfFovDiag * 1.05) return;
    if (dist < minDist) minDist = dist;
    if (angle < bestAngle) bestAngle = angle;
    anyVisibleSample = true;
  };

  testPoint(closestLonDeg, closestLatDeg);
  testPoint(lookClosestLon, lookClosestLat);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      testPoint(sampleLons[i]!, sampleLats[j]!);
    }
  }

  if (!anyVisibleSample && !lookInside) {
    return { visible: false, cssSizePx: 0, screenCenterAngleRad: bestAngle };
  }

  // 3. CSS screen-space size of tile (DPR-independent).
  const safeDist = Number.isFinite(minDist) ? Math.max(1000, minDist) : EARTH_RADIUS_M;
  const tileArcMeters =
    EARTH_RADIUS_M * Math.max(dLatRad, dLonRad * Math.max(0.2, Math.cos(closestLatDeg * DEG_TO_RAD)));
  // A hemisphere's arc overstates its size at a distance. No patch can
  // occupy more pixels than the whole visible globe.
  const globeDiameter = 2 * focalCssPx * horizonCos / Math.sqrt(Math.max(1e-8, 1 - horizonCos ** 2));
  const cssSizePx = Math.min(globeDiameter, (tileArcMeters / safeDist) * focalCssPx);

  return { visible: true, cssSizePx, screenCenterAngleRad: lookInside ? 0 : bestAngle };
}

/**
 * Plan the prioritized set of visible tiles for the current camera frustum.
 */
export function planFrustumTiles(
  camera: FrustumCameraSnapshot,
  options: FrustumPlanOptions,
): FrustumPlanResult {
  const maxZoom = Math.max(0, Math.min(4, options.maxZoom));
  const targetCssPixelsPerCell = options.targetCssPixelsPerCell ?? 8.5;
  // A tile has 62 interior cells; split if its projected CSS size exceeds threshold.
  const splitThresholdCssPx = targetCssPixelsPerCell * 62;
  const fastTurnLimit = options.fastTurnHoldbackRadPerSec ?? 1.2;
  const maxVisiblePerT = options.maxVisibleTilesPerTimestep ?? 48;

  const heldBackByFastTurn =
    camera.angularVelocityRadPerSec !== undefined &&
    Math.abs(camera.angularVelocityRadPerSec) > fastTurnLimit;

  const eyeDist = Math.hypot(camera.eyeEcef.x, camera.eyeEcef.y, camera.eyeEcef.z);
  const eyeDir = normalize3(camera.eyeEcef.x, camera.eyeEcef.y, camera.eyeEcef.z);
  const fwd = normalize3(camera.forwardEcef.x, camera.forwardEcef.y, camera.forwardEcef.z);
  const horizonCos = eyeDist > EARTH_RADIUS_M ? EARTH_RADIUS_M / eyeDist : 0.9999;

  const aspect = Math.max(0.25, Math.min(4.0, camera.viewportWidthCss / Math.max(1, camera.viewportHeightCss)));
  const halfFovY = Math.max(0.1, Math.min(Math.PI * 0.45, camera.fovYRad * 0.5));
  const halfFovDiag = Math.atan(Math.tan(halfFovY) * Math.hypot(1, aspect));
  const focalCssPx = (Math.max(1, camera.viewportHeightCss) * 0.5) / Math.tan(halfFovY);

  const visibleBounds = computeVisibleGeoBounds(camera);
  const eyeLatDeg = Math.asin(Math.max(-1, Math.min(1, eyeDir[2]))) / DEG_TO_RAD;
  const eyeLonDeg = Math.atan2(eyeDir[1], eyeDir[0]) / DEG_TO_RAD;
  const lookLatDeg = Math.asin(Math.max(-1, Math.min(1, visibleBounds.centerDir[2]))) / DEG_TO_RAD;
  const lookLonDeg = Math.atan2(visibleBounds.centerDir[1], visibleBounds.centerDir[0]) / DEG_TO_RAD;

  // Always pin z = 0 root tiles (2 x 1).
  const rootTiles: { coord: TileCoord; screenCenterAngleRad: number }[] = [
    { coord: { z: 0, x: 0, y: 0 }, screenCenterAngleRad: 0 },
    { coord: { z: 0, x: 1, y: 0 }, screenCenterAngleRad: 0 },
  ];

  // Quadtree traversal from z = 0 downward for visible fine tiles.
  const selectedFine: { coord: TileCoord; screenCenterAngleRad: number }[] = [];
  let maxSelectedZoom = 0;

  if (!heldBackByFastTurn && maxZoom > 0) {
    const stack: TileCoord[] = [
      { z: 0, x: 0, y: 0 },
      { z: 0, x: 1, y: 0 },
    ];
    while (stack.length > 0) {
      const tile = stack.pop()!;
      const evalRes = evaluateTileVisibility(
        tile.z,
        tile.x,
        tile.y,
        camera,
        eyeLonDeg,
        eyeLatDeg,
        lookLonDeg,
        lookLatDeg,
        eyeDir,
        fwd,
        horizonCos,
        halfFovDiag,
        focalCssPx,
      );
      if (!evalRes.visible) continue;

      const shouldSplit = tile.z < maxZoom && evalRes.cssSizePx > splitThresholdCssPx;
      if (shouldSplit) {
        const nextZ = tile.z + 1;
        const maxX = tilesXForZoom(nextZ);
        const maxY = tilesYForZoom(nextZ);
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const cx = tile.x * 2 + dx;
            const cy = tile.y * 2 + dy;
            if (cx < maxX && cy < maxY) {
              stack.push({ z: nextZ, x: cx, y: cy });
            }
          }
        }
      } else if (tile.z > 0) {
        if (tile.z > maxSelectedZoom) maxSelectedZoom = tile.z;
        selectedFine.push({ coord: tile, screenCenterAngleRad: evalRes.screenCenterAngleRad });
      }
    }
  }

  // Sort fine tiles center-first (smallest screenCenterAngleRad, then coarser zoom first for fast refinement).
  selectedFine.sort(
    (a, b) => a.screenCenterAngleRad - b.screenCenterAngleRad || a.coord.z - b.coord.z,
  );
  const cappedFine = selectedFine.slice(0, maxVisiblePerT);

  const visibleTiles: TileCoord[] = [
    ...rootTiles.map(r => r.coord),
    ...cappedFine.map(f => f.coord),
  ];

  // Build prioritized request queue across active timesteps (t0, t1) + optional prefetch (t2).
  const requests: PlannedTileRequest[] = [];
  const seen = new Set<string>();

  const pushTimestep = (t: number, timestepBasePriority: number, includeFine: boolean): void => {
    for (const root of rootTiles) {
      const key = `${t}:${root.coord.z}:${root.coord.x}:${root.coord.y}`;
      if (seen.has(key)) continue;
      seen.add(key);
      requests.push({
        t,
        z: root.coord.z,
        x: root.coord.x,
        y: root.coord.y,
        priority: timestepBasePriority + 1000, // Root tiles always load first
        pinned: true,
        screenCenterAngleRad: root.screenCenterAngleRad,
      });
    }
    if (!includeFine) return;
    for (const item of cappedFine) {
      const key = `${t}:${item.coord.z}:${item.coord.x}:${item.coord.y}`;
      if (seen.has(key)) continue;
      seen.add(key);
      // Higher priority = closer to screen center & coarser zoom fills first
      const centerBonus = Math.max(0, 200 - item.screenCenterAngleRad * 100);
      const zoomBonus = (maxZoom - item.coord.z) * 15;
      requests.push({
        t,
        z: item.coord.z,
        x: item.coord.x,
        y: item.coord.y,
        priority: timestepBasePriority + centerBonus + zoomBonus,
        pinned: false,
        screenCenterAngleRad: item.screenCenterAngleRad,
      });
    }
  };

  for (let i = 0; i < options.activeTimesteps.length; i++) {
    const t = options.activeTimesteps[i]!;
    pushTimestep(t, i === 0 ? 5000 : 4000, true);
  }
  if (
    options.prefetchTimestep !== undefined &&
    options.prefetchTimestep !== null &&
    !options.activeTimesteps.includes(options.prefetchTimestep)
  ) {
    // Prefetch next timestep at lower priority (roots + center fine tiles)
    pushTimestep(options.prefetchTimestep, 1000, !heldBackByFastTurn);
  }

  requests.sort((a, b) => b.priority - a.priority);

  return {
    requests,
    visibleTiles,
    maxSelectedZoom,
    heldBackByFastTurn,
    visibleBounds,
  };
}
