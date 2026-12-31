import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { buildGmocRibbonVertexWgsl } from "../src/render/webgpu/ribbonRender.wgsl.js";
import { buildGmocRibbonVertexGlsl } from "../src/render/webgl2/ribbonRender.glsl.js";

const SAMPLE_WGSL = `fn fossPanini(clip: vec4f, shape: vec4f, plane: vec4f) -> vec4f { return vec4f(clip.xy * plane.xy, clip.zw); }`;
const SAMPLE_GLSL = `vec4 fossPanini(vec4 clip, vec4 shape, vec4 plane) { return vec4(clip.xy * plane.xy, clip.zw); }`;

describe("GMOC Panini geometry projection support", () => {
  it("injects host fossPanini warp in WebGPU WGSL ribbon vertex shader before screen-space expansion", () => {
    const wgsl = buildGmocRibbonVertexWgsl(SAMPLE_WGSL);
    expect(wgsl).toContain(SAMPLE_WGSL);
    expect(wgsl).toContain("uniform fossPaniniShape");
    expect(wgsl).toContain("uniform fossPaniniPlane");
    const warpPos = wgsl.indexOf("fossPanini(uniforms.viewProjRTE");
    const ndcPos = wgsl.indexOf("let ndcCur = clipCur.xy / clipCur.w;");
    expect(warpPos).toBeGreaterThan(0);
    expect(ndcPos).toBeGreaterThan(warpPos);
  });

  it("injects host fossPanini warp in WebGL2 GLSL ribbon vertex shader before screen-space expansion", () => {
    const glsl = buildGmocRibbonVertexGlsl(SAMPLE_GLSL);
    expect(glsl).toContain(SAMPLE_GLSL);
    expect(glsl).toContain("uniform vec4 fossPaniniShape");
    expect(glsl).toContain("uniform vec4 fossPaniniPlane");
    const warpPos = glsl.indexOf("fossPanini(viewProjRTE");
    const ndcPos = glsl.indexOf("vec2 ndcCur = clipCur.xy / clipCur.w;");
    expect(warpPos).toBeGreaterThan(0);
    expect(ndcPos).toBeGreaterThan(warpPos);
  });

  it("wires host fossPanini warp in WebGL1 fallback and sea-surface scalar overlay", () => {
    const gl1Src = readFileSync(new URL("../src/render/webgl1/workerFallbackRenderer.ts", import.meta.url), "utf8");
    const overlaySrc = readFileSync(new URL("../src/render/scalarOverlay.ts", import.meta.url), "utf8");
    expect(gl1Src).toContain("fossPanini(viewProjRTE");
    expect(gl1Src).toContain("fossPaniniShape");
    expect(overlaySrc).toContain("fossPanini(");
    expect(overlaySrc).toContain("fossPaniniShape");
    expect(overlaySrc).toContain("fossPaniniPlane");
  });
});
