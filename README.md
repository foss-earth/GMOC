# `@foss-earth/gmoc`

Multi-depth 3D **Global Meridional Overturning Circulation (GMOC / AMOC)** and mesoscale ocean current visualization driven by NASA **ECCO2 / ECCO V4r4** ocean state estimates, integrated as a lazy **`GMOC`** tab in [`foss-earth/app`](https://github.com/foss-earth/app).

## Highlights

- **Zero startup cost:** Lazy-loaded strictly on demand when the `GMOC` tab opens or `gmoc.enabled=1` is active (0 KB JS and 0 KB ocean data during normal globe boot).
- **Static `.gmocpack` v1 archives:** One immutable binary pack per depth slab (`5 m` to `4000 m`), aproned `64 × 64` tiles (`62 × 62` interior + 1-texel overlap apron for seamless hardware bilinear filtering), signed-square-root velocity quantization (`< 0.002 m/s` error at deep AMOC velocities), bathymetry land-tile pruning, planar Paeth + native `deflate-raw` compression, and Morton Z-order payload layout for coalesced HTTP `206 Partial Content` Range streaming.
- **Fixed-memory GPU Tile Atlas + 2 KB Page Table:** `1024 × 1024` desktop (`512 × 512` mobile) LRU atlas with O(1) shader lookup across active shallow/deep and temporal `(t0, t1)` slots.
- **Multi-backend 3D ECEF ribbons:** WebGPU compute (`65k × 16`), WebGL2 1-row ring-buffer RTT (`32k × 12`), and WebGL1 worker fallback (`≤ 3k × 8`), with viewport-aware importance spawning, camera-relative (RTE) WGS84 precision, and strict `render-on-demand` compliance (0 draws/sec when paused).

## Package Exports

- `@foss-earth/gmoc` — Pure types, manifest validator, Morton/quadtree math, signed-sqrt quantization, `.gmocpack` reader/coalescer, presets, and settings specs (zero DOM, Node, or Babylon dependencies).
- `@foss-earth/gmoc/settings` — Declarative `@g-ai/tabs-ui` `gmoc.*` parameter descriptors.
- `@foss-earth/gmoc/stream` — Frustum tile planner, LRU atlas allocator, and worker-backed `.gmocpack` Range client.
- `@foss-earth/gmoc/render` — Multi-backend Babylon.js `createGmocLayer(...)` and optional scalar overlay.
- `@foss-earth/gmoc/panel` — `createGmocPanel(...)` returning `{ element, sync(), dispose() }`.
- `@foss-earth/gmoc/panel.css` — Host theme-token panel stylesheet.

## Development

```sh
npm install
npm run generate:fixture   # regenerate offline synthetic multi-LOD .gmocpack fixture into public/data/
npm run dev                # standalone WebGPU / WebGL2 harness on http://localhost:3610/
npm run check:implementation
```

## Documentation

- [Architecture & `.gmocpack` v1 format](docs/architecture.html)
- [NASA ECCO2 / ECCO V4r4 Data Pipeline](docs/data-pipeline.html)
- [Cross-repo design proposal](https://github.com/foss-earth/docs/blob/main/docs/proposals/gmoc.html)

## Project Policies

- [GNU Affero General Public License v3.0](LICENSE)
- [Third-party & NASA ECCO / ECCO2 notices](NOTICE)
- [Organization agent instructions](AGENTS.md)
