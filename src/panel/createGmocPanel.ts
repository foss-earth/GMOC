/**
 * `GMOC` tab UI panel returning `{ element, sync(), dispose() }`.
 *
 * Follows `docs/docs/ui-layout.md`:
 * - Compact wrapping paragraph grids (natural widths, no fixed equal columns)
 * - Shared segmented choice tracks (`createChoiceGroup` / `checkChoice` from `@g-ai/tabs-ui/browser`)
 * - Shared native-checkbox switches (`.foss-earth-choice.foss-earth-switch`)
 * - Zero floating HUDs or overlays — all controls live strictly inside the `GMOC` tab
 */

import { checkChoice, createChoiceGroup } from "@g-ai/tabs-ui/browser";
import {
  DEFAULT_GMOC_DEPTHS_METERS,
  type GmocColorBy,
  type GmocDensityTier,
  type GmocDepthMode,
  type GmocManifest,
  type GmocSpeedPreset,
  type GmocState,
  type GmocTelemetry,
} from "../format/manifest.js";
import { GMOC_PRESETS, type GmocCameraTarget, type GmocPreset } from "./presets.js";

export interface GmocPanelOptions {
  readonly document?: Document;
  readonly getState: () => GmocState;
  readonly setState: (partial: Partial<GmocState>) => void;
  readonly getManifest: () => GmocManifest | null;
  readonly getTelemetry: () => GmocTelemetry;
  readonly onFlyTo?: (camera: GmocCameraTarget, preset: GmocPreset) => void;
  /** Optional polling interval in ms while telemetry footer is open (default 400 ms). */
  readonly telemetryIntervalMs?: number;
}

export interface GmocPanelHandle {
  readonly element: HTMLElement;
  sync(): void;
  dispose(): void;
}

let nextGmocPanelId = 0;

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 KB";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatBackend(backend: GmocTelemetry["backend"]): string {
  switch (backend) {
    case "webgpu": return "WebGPU";
    case "webgl2": return "WebGL2";
    case "webgl1": return "WebGL1";
    default: return "Idle";
  }
}

function formatTimestamp(timestamps: readonly string[], timeIndex: number): string {
  if (timestamps.length === 0) return "—";
  const idx = ((Math.floor(timeIndex) % timestamps.length) + timestamps.length) % timestamps.length;
  const raw = timestamps[idx] ?? "";
  const m = /^(\d{4})-(\d{2})/.exec(raw);
  if (m) {
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const monthName = months[Math.max(0, Math.min(11, Number(m[2]) - 1))] ?? m[2];
    return `${monthName} ${m[1]}`;
  }
  return raw || `Step ${idx + 1}`;
}

function createSwitchRow(
  doc: Document,
  labelText: string,
  controlId: string,
): { row: HTMLLabelElement; input: HTMLInputElement } {
  const row = doc.createElement("label");
  row.className = "foss-earth-gmoc__switch-row";
  const text = doc.createElement("span");
  text.textContent = labelText;
  const track = doc.createElement("span");
  track.className = "foss-earth-choice foss-earth-switch";
  const input = doc.createElement("input");
  input.type = "checkbox";
  input.dataset.gmocControl = controlId;
  const knob = doc.createElement("span");
  knob.className = "foss-earth-switch__knob";
  track.append(input, knob);
  row.append(text, track);
  return { row, input };
}

function createStat(doc: Document, label: string, id: string): { el: HTMLElement; val: HTMLElement } {
  const el = doc.createElement("span");
  el.className = "foss-earth-gmoc__stat";
  const l = doc.createElement("span");
  l.className = "foss-earth-gmoc__stat-label";
  l.textContent = label;
  const val = doc.createElement("span");
  val.className = "foss-earth-gmoc__stat-value";
  val.dataset.gmocStat = id;
  val.textContent = "—";
  el.append(l, val);
  return { el, val };
}

export function createGmocPanel(options: GmocPanelOptions): GmocPanelHandle {
  const doc = options.document ?? document;
  const idPrefix = `foss-earth-gmoc-${++nextGmocPanelId}`;
  const element = doc.createElement("div");
  element.className = "foss-earth-status-section foss-earth-gmoc";

  const disposers: (() => void)[] = [];
  const on = <K extends keyof HTMLElementEventMap>(
    target: HTMLElement,
    type: K,
    listener: (ev: HTMLElementEventMap[K]) => void,
  ): void => {
    target.addEventListener(type, listener);
    disposers.push(() => target.removeEventListener(type, listener));
  };

  // ── 1. Master Toggle & Playback Row ─────────────────────────────────
  const mainSection = doc.createElement("section");
  mainSection.className = "foss-earth-gmoc__section";

  const masterRow = doc.createElement("div");
  masterRow.className = "foss-earth-gmoc__row";

  const enableSwitch = createSwitchRow(doc, "Enable GMOC", "enabled");
  const playBtn = doc.createElement("button");
  playBtn.type = "button";
  playBtn.className = "foss-earth-parameter__action foss-earth-gmoc__play-btn";
  playBtn.dataset.gmocControl = "playing";
  playBtn.textContent = "Pause";

  const speedGroupName = `${idPrefix}-speed`;
  const speedGroup = createChoiceGroup(
    speedGroupName,
    "Speed",
    [
      { id: "slow", label: "Slow" },
      { id: "normal", label: "Normal" },
      { id: "fast", label: "Fast" },
    ],
    doc,
  );
  speedGroup.dataset.gmocControl = "speed";
  masterRow.append(enableSwitch.row, playBtn, speedGroup);

  const timeRow = doc.createElement("div");
  timeRow.className = "foss-earth-gmoc__row foss-earth-gmoc__slider-row";
  const timeLabel = doc.createElement("span");
  timeLabel.className = "foss-earth-gmoc__label";
  timeLabel.textContent = "Time";
  const timeSlider = doc.createElement("input");
  timeSlider.type = "range";
  timeSlider.className = "foss-earth-gmoc__range";
  timeSlider.min = "0";
  timeSlider.max = "11";
  timeSlider.step = "0.05";
  timeSlider.dataset.gmocControl = "time-scrubber";
  timeSlider.setAttribute("aria-label", "Ocean climatology time");
  const timeValue = doc.createElement("span");
  timeValue.className = "foss-earth-gmoc__readout";
  timeValue.dataset.gmocReadout = "time";
  timeRow.append(timeLabel, timeSlider, timeValue);

  mainSection.append(masterRow, timeRow);

  // ── 2. Curated Jump Presets ─────────────────────────────────────────
  const presetSection = doc.createElement("section");
  presetSection.className = "foss-earth-gmoc__section";
  const presetRow = doc.createElement("div");
  presetRow.className = "foss-earth-gmoc__row";
  const presetTitle = doc.createElement("span");
  presetTitle.className = "foss-earth-gmoc__group-title";
  presetTitle.textContent = "Views";
  presetRow.append(presetTitle);

  let activePresetId: string | null = null;
  const presetButtons = new Map<string, HTMLButtonElement>();
  for (const preset of GMOC_PRESETS) {
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "foss-earth-parameter__action foss-earth-gmoc__preset-btn";
    btn.textContent = preset.label;
    btn.title = preset.description;
    btn.dataset.gmocPreset = preset.id;
    on(btn, "click", () => {
      activePresetId = preset.id;
      options.setState({
        enabled: true,
        mode: preset.mode,
        depthMeters: preset.depthMeters,
        deepDepthMeters: preset.deepDepthMeters,
        colorBy: preset.colorBy,
      });
      options.onFlyTo?.(preset.camera, preset);
      sync();
    });
    presetButtons.set(preset.id, btn);
    presetRow.append(btn);
  }
  presetSection.append(presetRow);

  // ── 3. Depth Controls ───────────────────────────────────────────────
  const depthSection = doc.createElement("section");
  depthSection.className = "foss-earth-gmoc__section";

  const depthTopRow = doc.createElement("div");
  depthTopRow.className = "foss-earth-gmoc__row";
  const modeGroupName = `${idPrefix}-mode`;
  const modeGroup = createChoiceGroup(
    modeGroupName,
    "Depth mode",
    [
      { id: "single", label: "Single Depth", shortLabel: "Single" },
      { id: "dual", label: "Dual Depth (AMOC)", shortLabel: "Dual (AMOC)" },
    ],
    doc,
  );
  modeGroup.dataset.gmocControl = "mode";
  depthTopRow.append(modeGroup);

  const shallowRow = doc.createElement("div");
  shallowRow.className = "foss-earth-gmoc__row foss-earth-gmoc__slider-row";
  const shallowLabel = doc.createElement("span");
  shallowLabel.className = "foss-earth-gmoc__label";
  shallowLabel.textContent = "Shallow";
  const shallowSlider = doc.createElement("input");
  shallowSlider.type = "range";
  shallowSlider.className = "foss-earth-gmoc__range";
  shallowSlider.min = "0";
  shallowSlider.max = String(DEFAULT_GMOC_DEPTHS_METERS.length - 1);
  shallowSlider.step = "1";
  shallowSlider.dataset.gmocControl = "shallow-depth";
  shallowSlider.setAttribute("aria-label", "Ocean depth level");
  const shallowValue = doc.createElement("span");
  shallowValue.className = "foss-earth-gmoc__readout";
  shallowValue.dataset.gmocReadout = "shallow-depth";
  shallowRow.append(shallowLabel, shallowSlider, shallowValue);

  const deepRow = doc.createElement("div");
  deepRow.className = "foss-earth-gmoc__row foss-earth-gmoc__slider-row";
  const deepLabel = doc.createElement("span");
  deepLabel.className = "foss-earth-gmoc__label";
  deepLabel.textContent = "Deep (AMOC)";
  const deepSelect = doc.createElement("select");
  deepSelect.className = "foss-earth-gmoc__select";
  deepSelect.dataset.gmocControl = "deep-depth";
  deepSelect.setAttribute("aria-label", "Deep AMOC depth level");
  deepRow.append(deepLabel, deepSelect);

  depthSection.append(depthTopRow, shallowRow, deepRow);

  // ── 4. Appearance Controls ──────────────────────────────────────────
  const appearSection = doc.createElement("section");
  appearSection.className = "foss-earth-gmoc__section";

  const colorRow = doc.createElement("div");
  colorRow.className = "foss-earth-gmoc__row";
  const colorGroupName = `${idPrefix}-color`;
  const colorGroup = createChoiceGroup(
    colorGroupName,
    "Color by",
    [
      { id: "depth", label: "Depth (NASA Beauty)", shortLabel: "Depth" },
      { id: "amoc", label: "AMOC Warm/Cold", shortLabel: "AMOC" },
      { id: "temperature", label: "Temperature", shortLabel: "Temp" },
      { id: "salinity", label: "Salinity", shortLabel: "Salinity" },
      { id: "speed", label: "Speed", shortLabel: "Speed" },
    ],
    doc,
  );
  colorGroup.dataset.gmocControl = "colorBy";
  colorRow.append(colorGroup);

  const densityRow = doc.createElement("div");
  densityRow.className = "foss-earth-gmoc__row";
  const densityGroupName = `${idPrefix}-density`;
  const densityGroup = createChoiceGroup(
    densityGroupName,
    "Density",
    [
      { id: "auto", label: "Auto" },
      { id: "low", label: "Low" },
      { id: "medium", label: "Medium", shortLabel: "Med" },
      { id: "high", label: "High" },
    ],
    doc,
  );
  densityGroup.dataset.gmocControl = "density";
  const overlaySwitch = createSwitchRow(doc, "Sea-surface tint", "scalarOverlay");
  densityRow.append(densityGroup, overlaySwitch.row);

  const trailRow = doc.createElement("div");
  trailRow.className = "foss-earth-gmoc__row foss-earth-gmoc__slider-row";
  const trailLabel = doc.createElement("span");
  trailLabel.className = "foss-earth-gmoc__label";
  trailLabel.textContent = "Trail length";
  const trailSlider = doc.createElement("input");
  trailSlider.type = "range";
  trailSlider.className = "foss-earth-gmoc__range";
  trailSlider.min = "0.4";
  trailSlider.max = "1.8";
  trailSlider.step = "0.1";
  trailSlider.dataset.gmocControl = "trailLength";
  trailSlider.setAttribute("aria-label", "Ribbon trail length");
  const trailValue = doc.createElement("span");
  trailValue.className = "foss-earth-gmoc__readout";
  trailValue.dataset.gmocReadout = "trailLength";
  trailRow.append(trailLabel, trailSlider, trailValue);

  appearSection.append(colorRow, densityRow, trailRow);

  // ── 5. Compact Collapsible Telemetry & Attribution Footer ───────────
  const footerDetails = doc.createElement("details");
  footerDetails.className = "foss-earth-panel-section foss-earth-gmoc__footer";
  const footerSummary = doc.createElement("summary");
  footerSummary.className = "foss-earth-panel-section__title";
  footerSummary.textContent = "Telemetry & attribution";
  const footerBody = doc.createElement("div");
  footerBody.className = "foss-earth-gmoc__footer-body";

  const statsRow = doc.createElement("div");
  statsRow.className = "foss-earth-gmoc__stats";
  const backendStat = createStat(doc, "Backend", "backend");
  const particlesStat = createStat(doc, "Particles", "particles");
  const tilesStat = createStat(doc, "Tiles", "tiles");
  const bytesStat = createStat(doc, "Streamed", "bytes");
  const zoomStat = createStat(doc, "Max LOD", "lod");
  statsRow.append(backendStat.el, particlesStat.el, tilesStat.el, bytesStat.el, zoomStat.el);

  const errorBanner = doc.createElement("p");
  errorBanner.className = "foss-earth-gmoc__error";
  errorBanner.hidden = true;

  const attribution = doc.createElement("p");
  attribution.className = "foss-earth-gmoc__attribution";
  attribution.textContent = "Ocean velocity, temperature & salinity derived from NASA ECCO / ECCO2 (MITgcm).";

  footerBody.append(statsRow, errorBanner, attribution);
  footerDetails.append(footerSummary, footerBody);

  element.append(mainSection, presetSection, depthSection, appearSection, footerDetails);

  // ── Helpers for available manifest depths ───────────────────────────
  let lastDepthSignature = "";
  let currentDepthList: number[] = [...DEFAULT_GMOC_DEPTHS_METERS];

  function refreshDepthOptions(): void {
    const manifest = options.getManifest();
    const depths = manifest
      ? manifest.depths.map(d => d.depthMeters)
      : [...DEFAULT_GMOC_DEPTHS_METERS];
    const sig = depths.join(",");
    if (sig === lastDepthSignature) return;
    lastDepthSignature = sig;
    currentDepthList = depths;

    const deepChoices = depths.filter(d => d >= 600);
    const list = deepChoices.length > 0 ? deepChoices : depths;
    deepSelect.replaceChildren();
    for (const d of list) {
      const opt = doc.createElement("option");
      opt.value = String(d);
      opt.textContent = `${d} m`;
      deepSelect.append(opt);
    }
  }

  function nearestIndex(list: readonly number[], target: number): number {
    let best = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < list.length; i++) {
      const diff = Math.abs(list[i]! - target);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = i;
      }
    }
    return best;
  }

  // ── Wire Event Listeners ────────────────────────────────────────────
  on(enableSwitch.input, "change", () => {
    options.setState({ enabled: enableSwitch.input.checked });
    sync();
  });

  on(playBtn, "click", () => {
    const st = options.getState();
    options.setState({ playing: !st.playing });
    sync();
  });

  on(speedGroup, "change", ev => {
    const target = ev.target as HTMLInputElement | null;
    if (target?.checked) {
      options.setState({ speed: target.value as GmocSpeedPreset });
      sync();
    }
  });

  on(timeSlider, "input", () => {
    options.setState({ timeIndex: Number(timeSlider.value) });
    sync();
  });

  on(modeGroup, "change", ev => {
    const target = ev.target as HTMLInputElement | null;
    if (target?.checked) {
      activePresetId = null;
      options.setState({ mode: target.value as GmocDepthMode });
      sync();
    }
  });

  on(shallowSlider, "input", () => {
    const st = options.getState();
    const list = st.mode === "dual"
      ? currentDepthList.filter(d => d <= 600)
      : currentDepthList;
    const activeList = list.length > 0 ? list : currentDepthList;
    const idx = Math.max(0, Math.min(activeList.length - 1, Number(shallowSlider.value)));
    activePresetId = null;
    options.setState({ depthMeters: activeList[idx]! });
    sync();
  });

  on(deepSelect, "change", () => {
    activePresetId = null;
    options.setState({ deepDepthMeters: Number(deepSelect.value) });
    sync();
  });

  on(colorGroup, "change", ev => {
    const target = ev.target as HTMLInputElement | null;
    if (target?.checked) {
      activePresetId = null;
      options.setState({ colorBy: target.value as GmocColorBy });
      sync();
    }
  });

  on(densityGroup, "change", ev => {
    const target = ev.target as HTMLInputElement | null;
    if (target?.checked) {
      options.setState({ density: target.value as GmocDensityTier });
      sync();
    }
  });

  on(overlaySwitch.input, "change", () => {
    options.setState({ scalarOverlay: overlaySwitch.input.checked });
    sync();
  });

  on(trailSlider, "input", () => {
    options.setState({ trailLength: Number(trailSlider.value) });
    sync();
  });

  // ── Sync DOM from State & Telemetry ─────────────────────────────────
  function syncTelemetry(): void {
    const tel = options.getTelemetry();
    backendStat.val.textContent = formatBackend(tel.backend);
    particlesStat.val.textContent = tel.activeParticles > 0
      ? `${tel.activeParticles.toLocaleString()} × ${tel.trailVertices}`
      : "0";
    tilesStat.val.textContent = tel.atlasCapacity > 0
      ? `${tel.residentTiles} / ${tel.atlasCapacity}`
      : "0 / 0";
    bytesStat.val.textContent = tel.rangeRequests > 0
      ? `${formatBytes(tel.streamedBytes)} (${tel.rangeRequests} req)`
      : formatBytes(tel.streamedBytes);
    zoomStat.val.textContent = `LOD ${tel.currentZoomMax}`;
    attribution.textContent = tel.attribution;
    if (tel.lastError) {
      errorBanner.textContent = tel.lastError;
      errorBanner.hidden = false;
    } else {
      errorBanner.hidden = true;
    }
  }

  function sync(): void {
    refreshDepthOptions();
    const st = options.getState();
    const manifest = options.getManifest();

    enableSwitch.input.checked = st.enabled;
    playBtn.textContent = st.playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", String(st.playing));
    playBtn.disabled = !st.enabled;

    checkChoice(speedGroup, speedGroupName, st.speed);
    checkChoice(modeGroup, modeGroupName, st.mode);
    checkChoice(colorGroup, colorGroupName, st.colorBy);
    checkChoice(densityGroup, densityGroupName, st.density);

    const timestamps = manifest?.timestamps ?? [];
    const maxTime = Math.max(1, timestamps.length - 0.01);
    timeSlider.max = String(maxTime);
    timeSlider.value = String(Math.max(0, Math.min(maxTime, st.timeIndex)));
    timeSlider.disabled = !st.enabled || timestamps.length <= 1;
    timeValue.textContent = formatTimestamp(timestamps, st.timeIndex);

    const isDual = st.mode === "dual";
    shallowLabel.textContent = isDual ? "Shallow" : "Depth";
    const shallowPool = isDual ? currentDepthList.filter(d => d <= 600) : currentDepthList;
    const activeShallowPool = shallowPool.length > 0 ? shallowPool : currentDepthList;
    shallowSlider.max = String(Math.max(0, activeShallowPool.length - 1));
    const sIdx = nearestIndex(activeShallowPool, st.depthMeters);
    shallowSlider.value = String(sIdx);
    shallowValue.textContent = `${activeShallowPool[sIdx]!} m`;

    deepRow.hidden = !isDual;
    if (isDual) {
      const deepOptions = [...deepSelect.options].map(o => Number(o.value));
      if (deepOptions.length > 0) {
        const dIdx = nearestIndex(deepOptions, st.deepDepthMeters);
        deepSelect.value = String(deepOptions[dIdx]!);
      }
    }

    overlaySwitch.input.checked = st.scalarOverlay;
    trailSlider.value = String(st.trailLength);
    trailValue.textContent = `${st.trailLength.toFixed(1)}×`;

    for (const [pid, btn] of presetButtons) {
      btn.setAttribute("aria-pressed", String(activePresetId === pid));
    }

    syncTelemetry();
  }

  let telemetryTimer: ReturnType<typeof setInterval> | null = null;
  const intervalMs = options.telemetryIntervalMs ?? 450;
  const syncTimerState = (): void => {
    const needPoll = footerDetails.open || options.getState().enabled;
    if (needPoll && telemetryTimer === null) {
      telemetryTimer = setInterval(() => {
        if (options.getState().enabled) {
          const st = options.getState();
          const manifest = options.getManifest();
          if (manifest && manifest.timestamps.length > 1) {
            timeSlider.value = String(st.timeIndex);
            timeValue.textContent = formatTimestamp(manifest.timestamps, st.timeIndex);
          }
          if (footerDetails.open) syncTelemetry();
        }
      }, intervalMs);
    } else if (!needPoll && telemetryTimer !== null) {
      clearInterval(telemetryTimer);
      telemetryTimer = null;
    }
  };

  on(footerDetails, "toggle", () => {
    if (footerDetails.open) syncTelemetry();
    syncTimerState();
  });

  sync();
  syncTimerState();

  return {
    element,
    sync() {
      sync();
      syncTimerState();
    },
    dispose(): void {
      if (telemetryTimer !== null) {
        clearInterval(telemetryTimer);
        telemetryTimer = null;
      }
      for (const fn of disposers) fn();
      disposers.length = 0;
      element.replaceChildren();
    },
  };
}
