/**
 * Shared internal contract implemented by WebGPU, WebGL2, and WebGL1 GMOC renderers.
 */

import type { Matrix } from "@babylonjs/core/Maths/math.vector.js";
import type { Scene } from "@babylonjs/core/scene.js";
import type { GmocBackendKind } from "../format/manifest.js";
import type { VisibleGeoBounds } from "../stream/frustumPlanner.js";

/** Optional host-supplied non-rectilinear clip-space vertex warp (e.g. Panini geometry projection). */
export interface GmocPaniniPort {
  /** GLSL `vec4 fossPanini(vec4 clip, vec4 shape, vec4 plane)` definition. */
  readonly vertexGlsl: string;
  /** WGSL `fn fossPanini(clip: vec4f, shape: vec4f, plane: vec4f) -> vec4f` definition. */
  readonly vertexWgsl: string;
  /** Returns per-frame `(shape, plane)` uniforms for the active scene camera. */
  getUniforms(scene: Scene): {
    readonly shape: readonly [number, number, number, number];
    readonly plane: readonly [number, number, number, number];
  };
}

export const IDENTITY_PANINI_VERTEX_GLSL = `vec4 fossPanini(vec4 clip, vec4 shape, vec4 plane) { return clip; }`;
export const IDENTITY_PANINI_VERTEX_WGSL = `fn fossPanini(clip: vec4f, shape: vec4f, plane: vec4f) -> vec4f { return clip; }`;
export const IDENTITY_PANINI_SHAPE: readonly [number, number, number, number] = Object.freeze([0, 0, 0, 0]);
export const IDENTITY_PANINI_PLANE: readonly [number, number, number, number] = Object.freeze([1, 1, 1, 1]);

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
  readonly paniniShape: readonly [number, number, number, number];
  readonly paniniPlane: readonly [number, number, number, number];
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
