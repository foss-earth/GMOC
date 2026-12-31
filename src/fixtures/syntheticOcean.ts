/**
 * Deterministic analytical global ocean model (gyres, western boundary jets,
 * mesoscale eddies, and 3D AMOC overturning: northward Gulf Stream over southward
 * North Atlantic Deep Water + abyssal Antarctic Bottom Water).
 *
 * Used for offline tests, fixture `.gmocpack` generation, and local dev before
 * real NASA ECCO2 / ECCO V4r4 `.gmocpack` archives are built via `pipeline/build_ecco_gmoc.py`.
 */

import { apronTexelLonLat, GMOC_TILE_APRON, GMOC_TILE_SIZE } from "../format/morton.js";
import { writeQuantizedTexel, type QuantizationParams } from "../format/quantize.js";

export interface SyntheticOceanSample {
  readonly isWet: boolean;
  readonly bathymetryMeters: number;
  readonly u: number;
  readonly v: number;
  readonly tempC: number;
  readonly salinityPsu: number;
}

export interface DepthQuantizationSpec extends QuantizationParams {
  readonly depthMeters: number;
  readonly label: string;
}

/** Per-depth quantization bounds tuned to NASA ECCO2 / ECCO V4r4 physical ranges. */
export const DEFAULT_DEPTH_SPECS: readonly DepthQuantizationSpec[] = Object.freeze([
  { depthMeters: 5, label: "5 m (Surface)", vMax: 2.5, tMin: -2.0, tMax: 32.0, sMin: 30.0, sMax: 38.0 },
  { depthMeters: 100, label: "100 m (Mixed Layer)", vMax: 2.0, tMin: -2.0, tMax: 29.0, sMin: 31.0, sMax: 37.8 },
  { depthMeters: 300, label: "300 m (Thermocline)", vMax: 1.4, tMin: -1.5, tMax: 23.0, sMin: 32.5, sMax: 37.0 },
  { depthMeters: 600, label: "600 m (Shallow/Deep)", vMax: 0.95, tMin: -1.0, tMax: 17.0, sMin: 33.4, sMax: 36.4 },
  { depthMeters: 1000, label: "1000 m (Intermediate)", vMax: 0.65, tMin: -0.5, tMax: 12.0, sMin: 33.8, sMax: 35.8 },
  { depthMeters: 1500, label: "1500 m (Upper NADW)", vMax: 0.42, tMin: -0.5, tMax: 8.5, sMin: 34.2, sMax: 35.5 },
  { depthMeters: 2500, label: "2500 m (Deep NADW)", vMax: 0.35, tMin: -0.5, tMax: 5.0, sMin: 34.4, sMax: 35.2 },
  { depthMeters: 4000, label: "4000 m (Abyssal AABW)", vMax: 0.25, tMin: -1.0, tMax: 3.0, sMin: 34.5, sMax: 35.0 },
]);

export const DEFAULT_MONTHLY_TIMESTAMPS: readonly string[] = Object.freeze([
  "2023-01-15",
  "2023-02-15",
  "2023-03-15",
  "2023-04-15",
  "2023-05-15",
  "2023-06-15",
  "2023-07-15",
  "2023-08-15",
  "2023-09-15",
  "2023-10-15",
  "2023-11-15",
  "2023-12-15",
]);

type Ring = readonly (readonly [number, number])[];

// Simplified [lonDeg, latDeg] continental polygons with bounding boxes for fast rejection.
interface PolyDef {
  readonly ring: Ring;
  readonly minLon: number;
  readonly maxLon: number;
  readonly minLat: number;
  readonly maxLat: number;
}

function makePoly(ring: Ring): PolyDef {
  let minLon = Infinity;
  let maxLon = -Infinity;
  let minLat = Infinity;
  let maxLat = -Infinity;
  for (const [lon, lat] of ring) {
    if (lon < minLon) minLon = lon;
    if (lon > maxLon) maxLon = lon;
    if (lat < minLat) minLat = lat;
    if (lat > maxLat) maxLat = lat;
  }
  return { ring, minLon, maxLon, minLat, maxLat };
}

const CONTINENT_POLYS: readonly PolyDef[] = [
  // North & Central America
  makePoly([
    [-168, 66], [-162, 70], [-140, 70], [-115, 69], [-95, 68], [-82, 63], [-92, 57],
    [-78, 52], [-64, 60], [-55, 52], [-60, 45], [-70, 42], [-75, 35], [-81, 30],
    [-80, 25], [-83, 29], [-90, 29], [-97, 26], [-96, 19], [-88, 21], [-83, 10],
    [-78, 8], [-82, 8], [-92, 15], [-105, 20], [-112, 30], [-118, 34], [-124, 42],
    [-125, 49], [-136, 58], [-152, 60], [-166, 60],
  ]),
  // Greenland
  makePoly([
    [-72, 77], [-55, 82], [-22, 82], [-18, 70], [-43, 60], [-53, 66], [-60, 75],
  ]),
  // South America
  makePoly([
    [-78, 9], [-71, 11], [-61, 10], [-50, 1], [-35, -6], [-38, -14], [-42, -23],
    [-53, -34], [-65, -42], [-68, -55], [-74, -52], [-73, -38], [-71, -18],
    [-81, -5], [-79, 2],
  ]),
  // Africa
  makePoly([
    [-17, 15], [-12, 28], [-6, 36], [10, 37], [25, 32], [33, 31], [43, 12], [51, 11],
    [41, -2], [40, -15], [33, -26], [20, -35], [15, -26], [12, -12], [9, 4],
    [-8, 5], [-16, 11],
  ]),
  // Madagascar
  makePoly([[44, -25], [47, -25], [50, -13], [48, -12], [44, -18]]),
  // Eurasia (West to East, split cleanly at +180)
  makePoly([
    [-9, 37], [-9, 43], [-2, 44], [-5, 48], [2, 51], [9, 55], [5, 61], [18, 69],
    [32, 70], [45, 67], [68, 73], [105, 77], [140, 73], [178, 67], [175, 60],
    [162, 55], [156, 51], [141, 53], [135, 44], [129, 35], [126, 38], [120, 39],
    [122, 31], [118, 24], [109, 20], [108, 12], [103, 1], [99, 8], [95, 16],
    [88, 22], [80, 9], [77, 8], [72, 22], [62, 25], [56, 26], [59, 22], [44, 13],
    [35, 29], [35, 36], [26, 38], [23, 36], [16, 38], [12, 44], [5, 43], [-5, 36],
  ]),
  // UK & Ireland
  makePoly([[-10, 52], [-6, 58], [2, 53], [1, 50], [-6, 50]]),
  // Iceland
  makePoly([[-24, 64], [-14, 64], [-14, 66.5], [-24, 66.5]]),
  // Japan
  makePoly([[130, 31], [136, 34], [141, 36], [145, 44], [140, 44], [137, 37], [131, 34]]),
  // Australia
  makePoly([
    [114, -22], [123, -16], [136, -12], [143, -11], [153, -27], [150, -37],
    [138, -35], [124, -34], [115, -34], [113, -26],
  ]),
  // New Zealand
  makePoly([[167, -46], [174, -41], [178, -37], [174, -35], [171, -41], [166, -45]]),
  // New Guinea
  makePoly([[132, -2], [141, -3], [150, -10], [145, -8], [136, -5]]),
  // Borneo & Sumatra
  makePoly([[109, 1], [118, 6], [117, -3], [110, -3]]),
  makePoly([[95, 5], [105, -6], [103, -6], [95, 2]]),
  // Cuba & Hispaniola
  makePoly([[-85, 22], [-75, 20], [-76, 19.5], [-84, 21.5]]),
  makePoly([[-74, 19], [-68.5, 18.5], [-71, 17.5], [-74, 18]]),
];

function pointInPoly(lon: number, lat: number, poly: PolyDef): boolean {
  if (lon < poly.minLon || lon > poly.maxLon || lat < poly.minLat || lat > poly.maxLat) return false;
  let inside = false;
  const ring = poly.ring;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i]![0];
    const yi = ring[i]![1];
    const xj = ring[j]![0];
    const yj = ring[j]![1];
    const intersect =
      yi > lat !== yj > lat &&
      lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointToSegmentDistDeg(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  const t = len2 > 1e-12 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2)) : 0;
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function minDistToPolyDeg(lon: number, lat: number, poly: PolyDef, cutoffDeg: number): number {
  if (
    lon < poly.minLon - cutoffDeg ||
    lon > poly.maxLon + cutoffDeg ||
    lat < poly.minLat - cutoffDeg ||
    lat > poly.maxLat + cutoffDeg
  ) {
    return cutoffDeg;
  }
  const ring = poly.ring;
  let best = cutoffDeg;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const d = pointToSegmentDistDeg(lon, lat, ring[j]![0], ring[j]![1], ring[i]![0], ring[i]![1]);
    if (d < best) best = d;
  }
  return best;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Signed distance from coastline in degrees (> 0 in open ocean, <= 0 on land).
 */
export function coastDistanceDeg(lonDeg: number, latDeg: number): number {
  // Antarctica continent (continental coast + Ross/Weddell ice shelves around -66.5..-72)
  const antLat = -66.8 + 2.8 * Math.cos((lonDeg + 35) * (Math.PI / 180)) - 2.2 * Math.sin((lonDeg - 90) * (Math.PI / 180));
  if (latDeg <= antLat) return latDeg - antLat;

  // Check continental polygons
  for (let i = 0; i < CONTINENT_POLYS.length; i++) {
    if (pointInPoly(lonDeg, latDeg, CONTINENT_POLYS[i]!)) {
      return -minDistToPolyDeg(lonDeg, latDeg, CONTINENT_POLYS[i]!, 15);
    }
  }

  let minD = Math.min(15, latDeg - antLat);
  for (let i = 0; i < CONTINENT_POLYS.length; i++) {
    const d = minDistToPolyDeg(lonDeg, latDeg, CONTINENT_POLYS[i]!, minD);
    if (d < minD) minD = d;
  }
  return minD;
}

/**
 * Analytical bathymetric depth in meters (> 0 in ocean, 0 on land).
 * Includes continental shelves, mid-ocean ridges, and deep abyssal plains so
 * deeper GMOC slabs (1500-4000 m) prune shallow seas and shelves realistically (>60% at 4000 m).
 */
export function syntheticBathymetryMeters(lonDeg: number, latDeg: number): number {
  const dist = coastDistanceDeg(lonDeg, latDeg);
  if (dist <= 0) return 0;

  // Shelf break & abyssal slope: mean ocean depth ~3700 m; deep abyssal plains (> 4000 m) sit in major basins.
  let depth = 50 + 2000 * smoothstep(0.0, 4.5, dist) + 2100 * smoothstep(7.0, 18.0, dist);

  // Shallow marginal seas, high-latitude basins & continental rises (< 4000 m)
  if (lonDeg > -95 && lonDeg < -75 && latDeg > 51 && latDeg < 64) depth *= 0.12; // Hudson Bay
  if (lonDeg > -5 && lonDeg < 12 && latDeg > 51 && latDeg < 61) depth *= 0.12; // North Sea
  if (lonDeg > 100 && lonDeg < 145 && latDeg > -14 && latDeg < 34) depth *= 0.45; // Western Pacific marginal seas / Sunda shelf
  if (lonDeg > -6 && lonDeg < 36 && latDeg > 30 && latDeg < 45) depth = Math.min(depth, 2200); // Mediterranean
  if (latDeg > 45) depth = Math.min(depth, 3550); // Subpolar North Atlantic / North Pacific / Arctic (< 4000 m)
  if (latDeg < -48) depth = Math.min(depth, 3750); // Southern Ocean continental rise & ridge system

  // Mid-Atlantic Ridge (~2600 m crest)
  const marLon = -32 + 12 * Math.sin(latDeg * 0.065);
  const dMar = Math.abs(lonDeg - marLon);
  if (latDeg > -55 && latDeg < 64 && dMar < 14) {
    depth -= 1850 * Math.exp(-(dMar * dMar) / 48);
  }

  // East Pacific Rise (~2800 m crest)
  const eprLon = -112 + 10 * Math.sin((latDeg + 15) * 0.05);
  const dEpr = Math.abs(lonDeg - eprLon);
  if (latDeg > -58 && latDeg < 30 && dEpr < 15) {
    depth -= 1750 * Math.exp(-(dEpr * dEpr) / 56);
  }

  // Indian Ocean Triple-Junction Ridge & Ninety East / Kerguelen plateaus
  const dInd = Math.abs(lonDeg - 70);
  if (latDeg > -52 && latDeg < 20 && dInd < 14) {
    depth -= 1650 * Math.exp(-(dInd * dInd) / 48);
  }

  // Subtle basin modulation (abyssal plains vs oceanic plateaus)
  const basinMod =
    320 * Math.sin(lonDeg * 0.07) * Math.cos(latDeg * 0.09) -
    220 * Math.cos((lonDeg - 30) * 0.05);
  depth += basinMod;

  return Math.max(0, depth);
}

/**
 * Gaussian jet helper contributing velocity (u, v) along a curved tangent direction.
 */
function addGaussianJet(
  lon: number,
  lat: number,
  lon0: number,
  lat0: number,
  sigmaLon: number,
  sigmaLat: number,
  angleRad: number,
  amp: number,
  out: [number, number],
): void {
  const dl = (lon - lon0) / sigmaLon;
  const da = (lat - lat0) / sigmaLat;
  const w = Math.exp(-0.5 * (dl * dl + da * da)) * amp;
  out[0] += Math.cos(angleRad) * w;
  out[1] += Math.sin(angleRad) * w;
}

/**
 * Divergence-free mesoscale eddy streamfunction centered around energetic ocean belts.
 */
function eddyStreamfunction(lonDeg: number, latDeg: number, phaseRad: number): number {
  const lon = lonDeg * (Math.PI / 180);
  const lat = latDeg * (Math.PI / 180);
  // Multi-scale Rossby-like westward-propagating eddies
  const w1 =
    Math.sin(lon * 11 + phaseRad + Math.sin(lat * 7) * 0.8) *
    Math.cos(lat * 9 - phaseRad * 0.5);
  const w2 =
    0.55 *
    Math.cos(lon * 19 - phaseRad * 2 + lat * 5) *
    Math.sin(lat * 15 + lon * 3 + phaseRad);
  const w3 =
    0.3 *
    Math.sin(lon * 29 + phaseRad * 3 - lat * 11) *
    Math.cos(lat * 23 - phaseRad * 2);

  // Concentrate mesoscale eddy energy along Gulf Stream, Kuroshio, Agulhas, and ACC
  const gsEnv = Math.exp(-((lonDeg + 58) ** 2 / 420 + (latDeg - 38) ** 2 / 65));
  const kurEnv = Math.exp(-((lonDeg - 152) ** 2 / 420 + (latDeg - 36) ** 2 / 65));
  const aguEnv = Math.exp(-((lonDeg - 18) ** 2 / 260 + (latDeg + 37) ** 2 / 65));
  const accEnv = Math.exp(-((latDeg + 52) ** 2 / 85));
  const energy = 0.14 + 0.95 * gsEnv + 0.85 * kurEnv + 0.9 * aguEnv + 0.55 * accEnv;

  return (w1 + w2 + w3) * energy;
}

/**
 * Evaluate the deterministic synthetic ocean state at (lonDeg, latDeg, depthMeters, timestep).
 */
export function sampleSyntheticOcean(
  lonDeg: number,
  latDeg: number,
  depthMeters: number,
  timestepIndex: number,
  timestepCount = 12,
): SyntheticOceanSample {
  const bathy = syntheticBathymetryMeters(lonDeg, latDeg);
  if (bathy <= depthMeters + 15) {
    return { isWet: false, bathymetryMeters: bathy, u: 0, v: 0, tempC: 0, salinityPsu: 0 };
  }

  const phase = ((timestepIndex % timestepCount) / Math.max(1, timestepCount)) * Math.PI * 2;
  const coastDist = coastDistanceDeg(lonDeg, latDeg);
  const coastMask = smoothstep(0.1, 2.2, coastDist);

  // Vertical regime weights:
  //   shallowWeight: strong 5-300 m, fades across 600 m boundary
  //   nadwWeight: peaks 1000-2500 m (North Atlantic Deep Water southward overturning limb)
  //   aabwWeight: peaks 3500-4000 m (Antarctic Bottom Water northward abyssal spreading)
  const shallowWeight = Math.exp(-depthMeters / 480);
  const nadwWeight = Math.exp(-((depthMeters - 1650) ** 2) / (2 * 750 * 750));
  const aabwWeight = smoothstep(2200, 3800, depthMeters);

  const vel: [number, number] = [0, 0];

  // ── 1. Surface & Thermocline Gyres + Western Boundary Jets (Perpetual Ocean 2) ──
  if (shallowWeight > 0.03) {
    const sVel: [number, number] = [0, 0];
    const latRad = latDeg * (Math.PI / 180);

    // Broad planetary zonal background (Trade winds -> westward equatorial, Westerlies -> eastward mid-lat, ACC)
    const eqWest = -0.52 * Math.exp(-((latDeg - 10) ** 2) / 55) - 0.56 * Math.exp(-((latDeg + 9) ** 2) / 60);
    const eqCounter = 0.65 * Math.exp(-((latDeg - 4.5) ** 2) / 8.5) * (1 + 0.25 * Math.cos(phase));
    const midLatEast =
      0.34 * Math.exp(-((latDeg - 42) ** 2) / 110) +
      0.42 * Math.exp(-((latDeg + 42) ** 2) / 120);
    const acc =
      (1.05 + 0.16 * Math.sin(lonDeg * 0.08 + phase)) *
      Math.exp(-((latDeg + 53 - 4.0 * Math.sin(lonDeg * 0.05)) ** 2) / 55);
    sVel[0] += eqWest + eqCounter + midLatEast + acc;

    // Gulf Stream + North Atlantic Drift (Florida -> Cape Hatteras -> Grand Banks -> Nordic Seas)
    const gsMeander = 1.6 * Math.sin(lonDeg * 0.22 - phase);
    addGaussianJet(lonDeg, latDeg, -78.5, 29.0, 2.8, 5.2, 1.32, 1.85, sVel); // Florida Current -> Hatteras
    addGaussianJet(lonDeg, latDeg, -71.0, 36.2 + gsMeander * 0.4, 5.5, 2.6, 0.48, 2.15, sVel); // Separation off Cape Hatteras
    addGaussianJet(lonDeg, latDeg, -56.0, 39.8 + gsMeander, 9.5, 3.0, 0.24, 1.75, sVel); // Gulf Stream Extension
    addGaussianJet(lonDeg, latDeg, -36.0, 46.5 + gsMeander * 0.7, 13.0, 4.2, 0.42, 1.05, sVel); // North Atlantic Drift
    addGaussianJet(lonDeg, latDeg, -14.0, 58.0, 11.0, 5.0, 0.72, 0.78, sVel); // Norwegian Atlantic Current (into AMOC sink!)
    // Canary Current + North Atlantic Subtropical Gyre return
    addGaussianJet(lonDeg, latDeg, -20.0, 26.0, 7.5, 9.5, -1.75, 0.55, sVel);
    // Labrador Current (cold southward along Canada)
    addGaussianJet(lonDeg, latDeg, -53.0, 53.0, 4.5, 8.0, -1.3, 0.65, sVel);

    // South Atlantic Gyre: Brazil Current (southward) + Benguela Current (northward)
    addGaussianJet(lonDeg, latDeg, -45.0, -28.0, 5.0, 11.0, -1.85, 0.95, sVel);
    addGaussianJet(lonDeg, latDeg, 8.0, -24.0, 6.0, 11.0, 1.78, 0.62, sVel);

    // Agulhas Current + Retroflection + Agulhas Rings into South Atlantic!
    addGaussianJet(lonDeg, latDeg, 31.0, -30.5, 3.6, 6.5, -2.25, 1.95, sVel); // Agulhas Jet
    addGaussianJet(lonDeg, latDeg, 20.5, -37.8, 4.8, 2.8, -2.85, 1.55, sVel); // Tip of Africa
    addGaussianJet(lonDeg, latDeg, 24.0, -40.8, 8.5, 2.6, 0.08, 1.45, sVel); // Agulhas Return Current
    // Animated Agulhas Ring shedding into South Atlantic
    const ringLon = 14 - ((timestepIndex % timestepCount) / timestepCount) * 14;
    const ringLat = -34 + ((timestepIndex % timestepCount) / timestepCount) * 4;
    const rdx = lonDeg - ringLon;
    const rdy = latDeg - ringLat;
    const rr = Math.hypot(rdx, rdy);
    if (rr > 0.2 && rr < 7.5) {
      const swirl = 1.15 * Math.exp(-((rr - 2.3) ** 2) / 3.2);
      sVel[0] += (-rdy / rr) * swirl;
      sVel[1] += (rdx / rr) * swirl;
    }

    // Kuroshio + Kuroshio Extension (Taiwan -> Japan -> North Pacific)
    const kurMeander = 1.5 * Math.sin(lonDeg * 0.2 - phase * 1.0);
    addGaussianJet(lonDeg, latDeg, 128.0, 26.5, 3.5, 5.5, 1.12, 1.75, sVel);
    addGaussianJet(lonDeg, latDeg, 139.0, 34.0, 5.0, 2.6, 0.45, 2.0, sVel);
    addGaussianJet(lonDeg, latDeg, 155.0, 36.2 + kurMeander, 12.0, 3.2, 0.08, 1.55, sVel);
    // California Current (southward)
    addGaussianJet(lonDeg, latDeg, -126.0, 34.0, 6.0, 12.0, -1.25, 0.55, sVel);
    // East Australian Current (southward)
    addGaussianJet(lonDeg, latDeg, 155.5, -28.0, 3.8, 9.0, -1.55, 1.15, sVel);

    // Somali Current (seasonal monsoon reversal!)
    const monsoonDir = Math.cos(phase - Math.PI * 0.9); // + in northern summer, - in winter
    addGaussianJet(lonDeg, latDeg, 51.0, 6.0, 4.5, 8.0, 1.05, 1.35 * monsoonDir, sVel);

    // Mesoscale eddies via centered finite-difference curl of streamfunction
    const eps = 0.25;
    const dPsiDLat = (eddyStreamfunction(lonDeg, latDeg + eps, phase) - eddyStreamfunction(lonDeg, latDeg - eps, phase)) / (2 * eps);
    const dPsiDLon = (eddyStreamfunction(lonDeg + eps, latDeg, phase) - eddyStreamfunction(lonDeg - eps, latDeg, phase)) / (2 * eps);
    const invCos = 1 / Math.max(0.25, Math.cos(latRad));
    sVel[0] += -dPsiDLat * 0.58;
    sVel[1] += dPsiDLon * invCos * 0.58;

    vel[0] += sVel[0] * shallowWeight;
    vel[1] += sVel[1] * shallowWeight;
  }

  // ── 2. Deep Meridional Overturning — North Atlantic Deep Water (NADW, 1000-2500 m) ──
  if (nadwWeight > 0.03) {
    const dVel: [number, number] = [0, 0];
    // Deep Western Boundary Current (DWBC) flowing SOUTHWARD directly underneath the Gulf Stream!
    addGaussianJet(lonDeg, latDeg, -32.0, 61.0, 9.0, 6.0, -2.35, 0.24, dVel); // Denmark Strait / Irminger overflow
    addGaussianJet(lonDeg, latDeg, -51.0, 52.0, 5.5, 9.0, -1.45, 0.28, dVel); // Labrador Sea DWBC
    addGaussianJet(lonDeg, latDeg, -66.0, 38.0, 6.5, 6.5, -2.45, 0.34, dVel); // Southward under Gulf Stream!
    addGaussianJet(lonDeg, latDeg, -73.0, 26.0, 5.5, 9.0, -1.72, 0.32, dVel); // Blake-Bahama Outer Ridge
    addGaussianJet(lonDeg, latDeg, -52.0, 8.0, 8.0, 9.5, -0.78, 0.28, dVel); // Cross-equatorial DWBC
    addGaussianJet(lonDeg, latDeg, -36.0, -16.0, 6.5, 14.0, -1.65, 0.26, dVel); // South Atlantic deep southward limb
    addGaussianJet(lonDeg, latDeg, -34.0, -40.0, 12.0, 7.0, -0.35, 0.25, dVel); // Joins ACC deep export
    // Deep ACC & Pacific/Indian deep interior drift
    dVel[0] += 0.32 * Math.exp(-((latDeg + 53) ** 2) / 70);
    // Deep western boundary return in Pacific (weak northward/recirculating)
    addGaussianJet(lonDeg, latDeg, 168.0, -15.0, 10.0, 20.0, 1.55, 0.14, dVel);
    addGaussianJet(lonDeg, latDeg, 155.0, 18.0, 12.0, 18.0, 1.45, 0.12, dVel);
    // Subtle deep eddies
    const eps = 0.4;
    const dPsiDLat = (eddyStreamfunction(lonDeg, latDeg + eps, phase * 0.5) - eddyStreamfunction(lonDeg, latDeg - eps, phase * 0.5)) / (2 * eps);
    const dPsiDLon = (eddyStreamfunction(lonDeg + eps, latDeg, phase * 0.5) - eddyStreamfunction(lonDeg - eps, latDeg, phase * 0.5)) / (2 * eps);
    dVel[0] += -dPsiDLat * 0.08;
    dVel[1] += dPsiDLon * 0.08;

    vel[0] += dVel[0] * nadwWeight;
    vel[1] += dVel[1] * nadwWeight;
  }

  // ── 3. Abyssal Overturning — Antarctic Bottom Water (AABW, 3500-4000 m) ──
  if (aabwWeight > 0.03) {
    const aVel: [number, number] = [0, 0];
    // Northward abyssal spreading from Weddell/Ross seas into Atlantic, Indian, and Pacific abyssal plains
    addGaussianJet(lonDeg, latDeg, -38.0, -45.0, 12.0, 14.0, 1.48, 0.14, aVel); // Argentine Basin northward AABW
    addGaussianJet(lonDeg, latDeg, -32.0, -12.0, 10.0, 18.0, 1.55, 0.11, aVel); // Brazil Basin northward AABW
    addGaussianJet(lonDeg, latDeg, 175.0, -35.0, 16.0, 18.0, 1.62, 0.12, aVel); // Samoan Passage Pacific AABW
    addGaussianJet(lonDeg, latDeg, 62.0, -30.0, 14.0, 16.0, 1.52, 0.10, aVel); // Crozet/Madagascar Basin AABW
    aVel[0] += 0.12 * Math.exp(-((latDeg + 56) ** 2) / 65);
    vel[0] += aVel[0] * aabwWeight;
    vel[1] += aVel[1] * aabwWeight;
  }

  const u = vel[0] * coastMask;
  const v = vel[1] * coastMask;

  // ── 4. Realistic Potential Temperature (deg C) & Salinity (PSU) ──
  const absLat = Math.abs(latDeg);
  const seasonalLatShift = 4.0 * Math.sin(phase) * (latDeg >= 0 ? 1 : -1);
  const effLat = Math.max(0, Math.min(90, absLat - seasonalLatShift));
  const surfaceT = -1.5 + 30.0 * Math.pow(Math.cos((effLat * Math.PI) / 180), 1.55);
  // Warm advection tongues along Gulf Stream, Kuroshio, Agulhas
  const warmTongue =
    4.2 * Math.exp(-((lonDeg + 62) ** 2 / 380 + (latDeg - 38) ** 2 / 75)) +
    3.5 * Math.exp(-((lonDeg - 146) ** 2 / 360 + (latDeg - 35) ** 2 / 75)) +
    3.2 * Math.exp(-((lonDeg - 26) ** 2 / 220 + (latDeg + 35) ** 2 / 65));
  const deepT = 1.2 + 2.2 * Math.exp(-depthMeters / 1800) * Math.cos((absLat * Math.PI) / 180);
  const tempC = deepT + (surfaceT + warmTongue - deepT) * Math.exp(-depthMeters / 420);

  // Atlantic is saltier (35.5-37.2 PSU subtropics, 34.95 NADW) than North Pacific (32.8-34.5 PSU)
  const inAtlantic = lonDeg > -85 && lonDeg < 20 ? 1 : 0;
  const subtropPeak = Math.exp(-((absLat - 26) ** 2) / 160);
  const surfaceS = 33.4 + 1.9 * subtropPeak + (inAtlantic ? 1.35 : -0.35) - 0.8 * smoothstep(55, 78, absLat);
  const deepS = 34.72 + (inAtlantic ? 0.24 * nadwWeight : -0.05);
  const salinityPsu = deepS + (surfaceS - deepS) * Math.exp(-depthMeters / 600);

  return {
    isWet: true,
    bathymetryMeters: bathy,
    u,
    v,
    tempC,
    salinityPsu,
  };
}

export interface GeneratedSyntheticTile {
  readonly rgba: Uint8Array;
  readonly wetCount: number;
  readonly totalTexels: number;
  readonly wetRatio: number;
  readonly meanSpeedNorm: number;
  readonly maxSpeedNorm: number;
}

/**
 * Render one 64x64 aproned RGBA8 quantized tile from the analytical ocean model.
 */
export function generateSyntheticTile(
  z: number,
  x: number,
  y: number,
  depthMeters: number,
  timestepIndex: number,
  params: QuantizationParams,
  timestepCount = 12,
  tileSize = GMOC_TILE_SIZE,
  apron = GMOC_TILE_APRON,
): GeneratedSyntheticTile {
  const totalTexels = tileSize * tileSize;
  const rgba = new Uint8Array(totalTexels * 4);
  let wetCount = 0;
  let speedSum = 0;
  let maxSpeed = 0;

  for (let ty = 0; ty < tileSize; ty++) {
    for (let tx = 0; tx < tileSize; tx++) {
      const { lonDeg, latDeg } = apronTexelLonLat(z, x, y, tx, ty, tileSize, apron);
      const sample = sampleSyntheticOcean(lonDeg, latDeg, depthMeters, timestepIndex, timestepCount);
      const off = (ty * tileSize + tx) * 4;
      writeQuantizedTexel(
        rgba,
        off,
        sample.isWet,
        sample.u,
        sample.v,
        sample.tempC,
        sample.salinityPsu,
        params,
      );
      if (sample.isWet) {
        wetCount++;
        const spd = Math.hypot(sample.u, sample.v);
        speedSum += spd;
        if (spd > maxSpeed) maxSpeed = spd;
      }
    }
  }

  const meanSpeed = wetCount > 0 ? speedSum / wetCount : 0;
  const meanSpeedNorm = Math.min(1, meanSpeed / Math.max(1e-6, params.vMax));
  const maxSpeedNorm = Math.min(1, maxSpeed / Math.max(1e-6, params.vMax));

  return {
    rgba,
    wetCount,
    totalTexels,
    wetRatio: wetCount / totalTexels,
    meanSpeedNorm,
    maxSpeedNorm,
  };
}
