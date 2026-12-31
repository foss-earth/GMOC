/**
 * Shared internal contract implemented by WebGPU, WebGL2, and WebGL1 GMOC renderers.
 */

import type { Matrix } from "@babylonjs/core/Maths/math.vector.js";
import type { GmocBackendKind } from "../format/manifest.js";
import type { VisibleGeoBounds } from "../stream/frustumPlanner.js";

export interface GmocRenderFrameParams {
  /** True when simulation should advance particles (playing); false when paused. */
  readonly advect: boolean;
  /** Physical simulation timestep in seconds per advection step (scales with speed preset & altitude). */
  readonly dtSimSeconds: number;
  readonly advectScale: number;
  readonly timeFrac: number;
  readonly dualDepth: boolean;
  readonly shallowVMax: number;
  readonly deepVMax: number;
  readonly visibleBounds: VisibleGeoBounds;
  readonly viewProjRTE: Matrix;
  readonly camEcefHi: readonly [number, number, number];
  readonly camEcefLo: readonly [number, number, number];
  readonly shallowAltOffsetM: number;
  readonly deepAltOffsetM: number;
  readonly viewportWidthPx: number;
  readonly viewportHeightPx: number;
  readonly ribbonWidthPx: number;
  readonly trailLengthScale: number;
  readonly colorModeIndex: number;
  readonly opacity: number;
}

export interface GmocBackendRenderer {
  readonly backend: GmocBackendKind;
  readonly particleCount: number;
  readonly trailVertices: number;
  setVisible(visible: boolean): void;
  resetParticles(): void;
  stepAndUpdate(frame: GmocRenderFrameParams): void;
  dispose(): void;
}
