/**
 * Standalone GMOC dev & verification harness (`npm run dev` inside `foss-earth/GMOC`).
 * Renders a WGS84 Earth globe on WebGPU (default) or WebGL2 (`?renderer=webgl2`),
 * mounts `createGmocLayer` + `createGmocPanel`, and exposes `window.__gmocDev` for
 * automated performance / JIT Range byte verification.
 */

import { ArcRotateCamera } from "@babylonjs/core/Cameras/arcRotateCamera.js";
import { Engine } from "@babylonjs/core/Engines/engine.js";
import { WebGPUEngine } from "@babylonjs/core/Engines/webgpuEngine.js";
import { HemisphericLight } from "@babylonjs/core/Lights/hemisphericLight.js";
import { StandardMaterial } from "@babylonjs/core/Materials/standardMaterial.js";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color.js";
import { Vector3 } from "@babylonjs/core/Maths/math.vector.js";
import { CreateSphere } from "@babylonjs/core/Meshes/Builders/sphereBuilder.js";
import { Scene } from "@babylonjs/core/scene.js";
import { createGmocLayer } from "./render/gmocLayer.js";
import { createGmocPanel } from "./panel/createGmocPanel.js";
import type { GmocCameraTarget } from "./panel/presets.js";
import "./panel/panel.css";

const EARTH_R = 6_378_137;

async function boot(): Promise<void> {
  const canvas = document.getElementById("renderCanvas") as HTMLCanvasElement;
  const dock = document.getElementById("panelDock") as HTMLElement;
  const params = new URLSearchParams(window.location.search);
  const requested = params.get("renderer")?.toLowerCase();

  let engine: Engine | WebGPUEngine;
  if (requested !== "webgl2" && requested !== "webgl1" && typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const wgpu = new WebGPUEngine(canvas, { antialias: true });
      await wgpu.initAsync();
      engine = wgpu;
    } catch {
      engine = new Engine(canvas, true, { disableWebGL2Support: requested === "webgl1" });
    }
  } else {
    engine = new Engine(canvas, true, { disableWebGL2Support: requested === "webgl1" });
  }

  const scene = new Scene(engine);
  scene.clearColor = new Color4(0.015, 0.03, 0.07, 1);

  const camera = new ArcRotateCamera("gmoc-dev-cam", -0.7, 1.15, EARTH_R * 2.8, Vector3.Zero(), scene);
  camera.upVector = new Vector3(0, 0, 1);
  camera.minZ = 10_000;
  camera.maxZ = EARTH_R * 20;
  camera.lowerRadiusLimit = EARTH_R * 1.06;
  camera.upperRadiusLimit = EARTH_R * 6.0;
  camera.wheelPrecision = 0.00008;
  camera.attachControl(canvas, true);

  const light = new HemisphericLight("gmoc-dev-light", new Vector3(0.4, 0.8, 0.4), scene);
  light.intensity = 0.9;

  // Dark bathymetric WGS84 reference ellipsoid
  const earth = CreateSphere("gmoc-dev-earth", { diameterX: EARTH_R * 2, diameterY: EARTH_R * 2, diameterZ: EARTH_R * 2 * (1 - 1 / 298.257223563), segments: 64 }, scene);
  const earthMat = new StandardMaterial("gmoc-dev-earth-mat", scene);
  earthMat.diffuseColor = new Color3(0.03, 0.07, 0.14);
  earthMat.specularColor = new Color3(0.02, 0.04, 0.08);
  earthMat.emissiveColor = new Color3(0.015, 0.035, 0.075);
  earth.material = earthMat;

  let renderDirty = true;
  const layer = createGmocLayer({
    scene,
    initialState: {
      enabled: true,
      playing: true,
      mode: "dual",
      depthMeters: 5,
      deepDepthMeters: 1500,
      colorBy: "depth",
      dataUrl: "/data/manifest.json",
    },
    requestRender: () => {
      renderDirty = true;
    },
  });

  const flyTo = (target: GmocCameraTarget): void => {
    const latRad = (target.latDeg * Math.PI) / 180;
    const lonRad = (target.lonDeg * Math.PI) / 180;
    // Place ArcRotateCamera along the ECEF direction of (lat, lon)
    const r = EARTH_R + target.zoomMeters;
    const cosLat = Math.cos(latRad);
    camera.setPosition(new Vector3(r * cosLat * Math.cos(lonRad), r * cosLat * Math.sin(lonRad), r * Math.sin(latRad)));
    renderDirty = true;
  };

  const panel = createGmocPanel({
    document,
    getState: () => layer.getState(),
    setState: partial => layer.setState(partial),
    getManifest: () => layer.getManifest(),
    getTelemetry: () => layer.getTelemetry(),
    onFlyTo: cam => flyTo(cam),
  });
  dock.append(panel.element);

  camera.onViewMatrixChangedObservable.add(() => {
    renderDirty = true;
  });

  let framesDrawn = 0;
  engine.runRenderLoop(() => {
    if (!renderDirty && !layer.needsContinuousRender()) return;
    renderDirty = false;
    layer.update({
      nowMs: performance.now(),
      camera,
      viewportWidthCss: canvas.clientWidth || window.innerWidth,
      viewportHeightCss: canvas.clientHeight || window.innerHeight,
    });
    scene.render();
    framesDrawn++;
  });

  window.addEventListener("resize", () => {
    engine.resize();
    renderDirty = true;
  });

  (window as unknown as Record<string, unknown>).__gmocDev = {
    layer,
    panel,
    flyTo,
    getFramesDrawn: () => framesDrawn,
  };
}

void boot();
