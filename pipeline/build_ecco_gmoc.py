#!/usr/bin/env python3
"""
Offline static `.gmocpack` v1 dataset builder for NASA ECCO2 Cube92 (0.25°)
and NASA ECCO V4r4 (0.5°) ocean state estimates.

Produces static GitHub Pages-compatible archives (one `.gmocpack` per depth slab
plus one `manifest.json`) matching the exact binary contract in `src/format/packReader.ts`.

Examples:
  # Stream real NASA ECCO2 Cube92 (0.25°, 50 levels, 12 monthly 2018 snapshots)
  # directly from the public NASA NAS ECCO Data Portal (no credentials required):
  python3 pipeline/build_ecco_gmoc.py --source ecco2-nas --out public/data \
    --max-zoom 3 --deep-max-zoom 2 --scalar-bits 6 --cache-dir /tmp/ecco2_cache

  # Build from local ECCO2 NetCDF/Zarr directory (0.25° Cube92, LOD 0..3):
  python3 pipeline/build_ecco_gmoc.py --source ecco2 --input /data/ecco2 --out public/data --max-zoom 3

  # Build from NASA PO.DAAC ECCO V4r4 via earthaccess (0.5°, 12 monthly means):
  python3 pipeline/build_ecco_gmoc.py --source eccov4r4 --year 2017 --out public/data --max-zoom 3

  # Smoke-test the Python binary pack writer offline without NASA credentials:
  python3 pipeline/build_ecco_gmoc.py --source smoke --out build/smoke-py --max-zoom 1 --timesteps 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise SystemExit("numpy is required: pip install -r pipeline/requirements.txt") from exc

GMOCPACK_MAGIC = b"GMOCPK01"
GMOCPACK_VERSION = 1
GMOCPACK_HEADER_BYTES = 64
GMOCPACK_ENTRY_BYTES = 16
GMOCPACK_CODEC_PAETH_DEFLATE_RAW = 2
GMOCPACK_FLAG_PAETH = 1 << 0
GMOCPACK_FLAG_DEFLATE_RAW = 1 << 1

TILE_SIZE = 64
TILE_APRON = 1
TILE_INTERIOR = TILE_SIZE - 2 * TILE_APRON  # 62

# Public NASA Ames NAS ECCO2 Cube92 (cs_510, 1440x720x50, 0.25 deg) archive
NAS_ECCO2_BASE_URL = "https://data.nas.nasa.gov/ecco/cs_510"
# 12 monthly-spaced 2018 snapshots where UVEL, VVEL, THETA, and SALT are all published
DEFAULT_NAS_ECCO2_DATES: Tuple[str, ...] = (
    "20180115",
    "20180220",
    "20180313",
    "20180412",
    "20180503",
    "20180614",
    "20180714",
    "20180816",
    "20180912",
    "20181012",
    "20181114",
    "20181214",
)
# ECCO2 Cube92 50-level DEPTH_T grid (meters, positive down)
ECCO2_DEPTH_T = np.array(
    [
        5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.03, 95.1,
        105.31, 115.87, 127.15, 139.74, 154.47, 172.4, 194.74, 222.71, 257.47, 299.93,
        350.68, 409.93, 477.47, 552.71, 634.73, 722.4, 814.47, 909.74, 1007.16, 1105.91,
        1205.54, 1306.2, 1409.15, 1517.09, 1634.18, 1765.14, 1914.15, 2084.03, 2276.23, 2491.25,
        2729.25, 2990.25, 3274.25, 3581.25, 3911.25, 4264.25, 4640.25, 5039.25, 5461.25, 5906.25,
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class DepthSpec:
    depth_meters: float
    label: str
    v_max: float
    t_min: float
    t_max: float
    s_min: float
    s_max: float


CURATED_DEPTHS: Tuple[DepthSpec, ...] = (
    DepthSpec(5.0, "5 m (Surface)", 2.5, -2.0, 32.0, 30.0, 38.0),
    DepthSpec(100.0, "100 m (Mixed Layer)", 2.0, -2.0, 29.0, 31.0, 37.8),
    DepthSpec(300.0, "300 m (Thermocline)", 1.4, -2.0, 23.0, 32.5, 37.0),
    DepthSpec(600.0, "600 m (Shallow/Deep)", 0.95, -2.0, 17.0, 33.4, 36.4),
    DepthSpec(1000.0, "1000 m (Intermediate)", 0.65, -2.0, 12.0, 33.8, 35.8),
    DepthSpec(1500.0, "1500 m (Upper NADW)", 0.50, -2.0, 8.5, 34.2, 35.5),
    DepthSpec(2500.0, "2500 m (Deep NADW)", 0.45, -2.0, 5.0, 34.4, 35.2),
    DepthSpec(4000.0, "4000 m (Abyssal AABW)", 0.35, -2.0, 3.0, 34.5, 35.0),
)


def morton2d(x: int, y: int) -> int:
    def part1by1(v: int) -> int:
        v &= 0xFF
        v = (v | (v << 4)) & 0x0F0F
        v = (v | (v << 2)) & 0x3333
        v = (v | (v << 1)) & 0x5555
        return v

    return (part1by1(x) | (part1by1(y) << 1)) & 0xFFFF


def encode_tile_key(t: int, z: int, x: int, y: int) -> int:
    return (((t & 0xFFF) << 20) | ((z & 0xF) << 16) | morton2d(x, y)) & 0xFFFFFFFF


def pack_entry_flags(codec: int, wet_ratio: float, mean_speed_norm: float, max_speed_norm: float) -> int:
    wet8 = max(0, min(255, round(wet_ratio * 255.0)))
    mean8 = max(0, min(255, round(mean_speed_norm * 255.0)))
    max8 = max(0, min(255, round(max_speed_norm * 255.0)))
    return ((codec & 0xF) | (wet8 << 8) | (mean8 << 16) | (max8 << 24)) & 0xFFFFFFFF


def quantize_tile_rgba(
    u: np.ndarray,
    v: np.ndarray,
    temp: np.ndarray,
    sal: np.ndarray,
    wet: np.ndarray,
    spec: DepthSpec,
    scalar_bits: int = 8,
) -> Tuple[np.ndarray, int, float, float]:
    """
    Quantize a (64, 64) slab slice into RGBA8 uint8 using exact signed-sqrt velocity encoding.
    Velocities (R, G) always preserve full 8-bit signed-sqrt precision; scalar_bits (6..8)
    optionally coarsens Temperature (B) and Salinity (A >= 1 when wet) for smaller archives.
    """
    h, w = u.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 128
    rgba[..., 1] = 128

    wet_mask = wet.astype(bool) & np.isfinite(u) & np.isfinite(v)
    wet_count = int(np.count_nonzero(wet_mask))
    if wet_count == 0:
        return rgba, 0, 0.0, 0.0

    def enc_vel(arr: np.ndarray) -> np.ndarray:
        norm = np.clip(arr / spec.v_max, -1.0, 1.0)
        s = np.sign(norm) * np.sqrt(np.abs(norm))
        return np.clip(np.rint(s * 127.0 + 128.0), 1, 255).astype(np.uint8)

    u_q = enc_vel(np.where(wet_mask, u, 0.0))
    v_q = enc_vel(np.where(wet_mask, v, 0.0))
    t_norm = np.clip(
        (np.where(wet_mask & np.isfinite(temp), temp, spec.t_min) - spec.t_min)
        / (spec.t_max - spec.t_min),
        0.0,
        1.0,
    )
    t_q = np.rint(t_norm * 255.0).astype(np.uint8)
    s_norm = np.clip(
        (np.where(wet_mask & np.isfinite(sal), sal, spec.s_min) - spec.s_min)
        / (spec.s_max - spec.s_min),
        0.0,
        1.0,
    )
    s_q = (1 + np.rint(s_norm * 254.0)).astype(np.uint8)

    if scalar_bits < 8:
        step = 1 << (8 - max(4, min(8, scalar_bits)))
        t_q = ((t_q // step) * step).astype(np.uint8)
        s_q = (1 + (((s_q - 1) // step) * step)).astype(np.uint8)

    rgba[..., 0] = np.where(wet_mask, u_q, 128)
    rgba[..., 1] = np.where(wet_mask, v_q, 128)
    rgba[..., 2] = np.where(wet_mask, t_q, 0)
    rgba[..., 3] = np.where(wet_mask, s_q, 0)

    speeds = np.hypot(u[wet_mask], v[wet_mask])
    mean_speed_norm = float(min(1.0, np.mean(speeds) / spec.v_max))
    max_speed_norm = float(min(1.0, np.max(speeds) / spec.v_max))
    return rgba, wet_count, mean_speed_norm, max_speed_norm


def paeth_encode_planar(rgba: np.ndarray) -> bytes:
    """Vectorized planar Paeth residual filter matching `paethEncodePlanar` in TypeScript bit-for-bit."""
    planes = []
    for c in range(4):
        ch = rgba[:, :, c].astype(np.int32)
        left = np.zeros_like(ch)
        left[:, 1:] = ch[:, :-1]
        up = np.zeros_like(ch)
        up[1:, :] = ch[:-1, :]
        up_left = np.zeros_like(ch)
        up_left[1:, 1:] = ch[:-1, :-1]

        p = left + up - up_left
        pa = np.abs(p - left)
        pb = np.abs(p - up)
        pc = np.abs(p - up_left)
        pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, up_left))
        residual = ((ch - pred) & 0xFF).astype(np.uint8)
        planes.append(residual.tobytes())
    return b"".join(planes)


def compress_deflate_raw(raw: bytes) -> bytes:
    comp = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-15)
    return comp.compress(raw) + comp.flush()


def area_resample_equirect(
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    field: np.ndarray,
    out_h: int,
    out_w: int,
) -> np.ndarray:
    """
    Exact wet-aware box/area average from a regular global (lat, lon) grid onto
    equirectangular (out_h, out_w) covering lon [-180, +180), lat [+90, -90].
    Prevents sub-Nyquist aliasing when downsampling 0.25° ECCO2 into pyramid LODs.
    """
    lon_norm = ((src_lon + 180.0) % 360.0) - 180.0
    lon_order = np.argsort(lon_norm)
    lat_order = np.argsort(src_lat)[::-1]  # Descending: +90 (north) -> -90 (south)
    grid = field[np.ix_(lat_order, lon_order)]

    in_h, in_w = grid.shape
    if out_h > in_h or out_w > in_w:
        # Upsampling: fall back to wet-aware bilinear interpolation
        dst_lon = ((np.arange(out_w) + 0.5) / out_w) * 360.0 - 180.0
        dst_lat = 90.0 - ((np.arange(out_h) + 0.5) / out_h) * 180.0
        return resample_equirect_bilinear(src_lon, src_lat, field, dst_lon, dst_lat)

    valid = np.isfinite(grid).astype(np.float64)
    val = np.where(np.isfinite(grid), grid, 0.0)

    def rebin_1d(arr: np.ndarray, wgt: np.ndarray, n_out: int, axis: int) -> Tuple[np.ndarray, np.ndarray]:
        n_in = arr.shape[axis]
        edges = np.linspace(0.0, float(n_in), n_out + 1)
        pad_shape = list(arr.shape)
        pad_shape[axis] = 1
        zero = np.zeros(pad_shape, dtype=np.float64)
        c_arr = np.concatenate((zero, np.cumsum(arr, axis=axis)), axis=axis)
        c_wgt = np.concatenate((zero, np.cumsum(wgt, axis=axis)), axis=axis)
        i0 = np.clip(np.floor(edges).astype(np.int64), 0, n_in)
        i1 = np.clip(i0 + 1, 0, n_in)
        frac = edges - i0
        if axis == 0:
            s_arr = c_arr[i0, :] * (1.0 - frac)[:, None] + c_arr[i1, :] * frac[:, None]
            s_wgt = c_wgt[i0, :] * (1.0 - frac)[:, None] + c_wgt[i1, :] * frac[:, None]
            return np.diff(s_arr, axis=0), np.diff(s_wgt, axis=0)
        s_arr = c_arr[:, i0] * (1.0 - frac)[None, :] + c_arr[:, i1] * frac[None, :]
        s_wgt = c_wgt[:, i0] * (1.0 - frac)[None, :] + c_wgt[:, i1] * frac[None, :]
        return np.diff(s_arr, axis=1), np.diff(s_wgt, axis=1)

    v1, w1 = rebin_1d(val, valid, out_h, axis=0)
    v2, w2 = rebin_1d(v1, w1, out_w, axis=1)
    cell_area = (float(in_h) / float(out_h)) * (float(in_w) / float(out_w))
    return np.where(w2 >= 0.35 * cell_area, v2 / np.maximum(w2, 1e-12), np.nan)


def resample_equirect_bilinear(
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    field: np.ndarray,
    dst_lon: np.ndarray,
    dst_lat: np.ndarray,
) -> np.ndarray:
    """Wet-aware bilinear resampling of a global (lat, lon) field with antimeridian wrap."""
    lon_norm = ((src_lon + 180.0) % 360.0) - 180.0
    lon_order = np.argsort(lon_norm)
    lon_sorted = lon_norm[lon_order]

    lat_order = np.argsort(src_lat)
    lat_sorted = src_lat[lat_order]

    grid = field[np.ix_(lat_order, lon_order)]

    lon_ext = np.concatenate(([lon_sorted[-1] - 360.0], lon_sorted, [lon_sorted[0] + 360.0]))
    grid_ext = np.concatenate((grid[:, -1:], grid, grid[:, :1]), axis=1)

    ix = np.searchsorted(lon_ext, dst_lon, side="right") - 1
    ix = np.clip(ix, 0, len(lon_ext) - 2)
    tx = (dst_lon - lon_ext[ix]) / np.maximum(1e-9, lon_ext[ix + 1] - lon_ext[ix])

    iy = np.searchsorted(lat_sorted, dst_lat, side="right") - 1
    iy = np.clip(iy, 0, len(lat_sorted) - 2)
    ty = np.clip((dst_lat - lat_sorted[iy]) / np.maximum(1e-9, lat_sorted[iy + 1] - lat_sorted[iy]), 0.0, 1.0)

    v00 = grid_ext[np.ix_(iy, ix)]
    v10 = grid_ext[np.ix_(iy, ix + 1)]
    v01 = grid_ext[np.ix_(iy + 1, ix)]
    v11 = grid_ext[np.ix_(iy + 1, ix + 1)]

    w00 = (1.0 - ty)[:, None] * (1.0 - tx)[None, :]
    w10 = (1.0 - ty)[:, None] * tx[None, :]
    w01 = ty[:, None] * (1.0 - tx)[None, :]
    w11 = ty[:, None] * tx[None, :]

    valid00 = np.isfinite(v00)
    valid10 = np.isfinite(v10)
    valid01 = np.isfinite(v01)
    valid11 = np.isfinite(v11)

    w_sum = (
        np.where(valid00, w00, 0.0)
        + np.where(valid10, w10, 0.0)
        + np.where(valid01, w01, 0.0)
        + np.where(valid11, w11, 0.0)
    )
    acc = (
        np.where(valid00, v00 * w00, 0.0)
        + np.where(valid10, v10 * w10, 0.0)
        + np.where(valid01, v01 * w01, 0.0)
        + np.where(valid11, v11 * w11, 0.0)
    )
    return np.where(w_sum > 0.35, acc / np.maximum(w_sum, 1e-9), np.nan)


def write_gmocpack(
    out_path: Path,
    spec: DepthSpec,
    max_zoom: int,
    timestep_count: int,
    records: List[Tuple[int, int, int, int, bytes, float, float, float]],
) -> Tuple[int, str]:
    """
    Assemble and write a `.gmocpack` v1 archive:
      - Payloads ordered by (z, t, morton2D(x, y)) for spatial Range coalescing
      - Directory sorted ascending by tileKey for O(log N) binary search
    """
    payload_ordered = sorted(records, key=lambda r: (r[1], r[0], morton2d(r[2], r[3])))

    placed = []
    offset = 0
    for t, z, x, y, blob, wet_ratio, mean_spd, max_spd in payload_ordered:
        if len(blob) == 0:
            continue
        tile_key = encode_tile_key(t, z, x, y)
        flags = pack_entry_flags(GMOCPACK_CODEC_PAETH_DEFLATE_RAW, wet_ratio, mean_spd, max_spd)
        placed.append((tile_key, offset, len(blob), flags, blob))
        offset += len(blob)

    dir_ordered = sorted(placed, key=lambda item: item[0])
    dir_offset = GMOCPACK_HEADER_BYTES
    dir_length = len(dir_ordered) * GMOCPACK_ENTRY_BYTES

    header = struct.pack(
        "<8sHHHHBBHffffffQII4x",
        GMOCPACK_MAGIC,
        GMOCPACK_VERSION,
        GMOCPACK_FLAG_PAETH | GMOCPACK_FLAG_DEFLATE_RAW,
        TILE_SIZE,
        TILE_APRON,
        max_zoom,
        0,
        timestep_count,
        float(spec.depth_meters),
        float(spec.v_max),
        float(spec.t_min),
        float(spec.t_max),
        float(spec.s_min),
        float(spec.s_max),
        dir_offset,
        dir_length,
        len(dir_ordered),
    )
    assert len(header) == GMOCPACK_HEADER_BYTES

    dir_buf = bytearray(dir_length)
    for idx, (tile_key, byte_off, byte_len, flags, _) in enumerate(dir_ordered):
        struct.pack_into("<IIII", dir_buf, idx * GMOCPACK_ENTRY_BYTES, tile_key, byte_off, byte_len, flags)

    hasher = hashlib.sha256()
    total_bytes = 0
    with out_path.open("wb") as fh:
        fh.write(header)
        hasher.update(header)
        total_bytes += len(header)

        fh.write(dir_buf)
        hasher.update(dir_buf)
        total_bytes += len(dir_buf)

        for _, _, _, _, blob in placed:
            fh.write(blob)
            hasher.update(blob)
            total_bytes += len(blob)

    return total_bytes, hasher.hexdigest()


def parse_nc3_4d_data_offset(head_bytes: bytes) -> int:
    """Parse a NetCDF-3 classic (`CDF\\x01`) header and return the byte offset of its 4D float32 variable."""
    if head_bytes[:4] != b"CDF\x01":
        raise ValueError(f"Expected NetCDF-3 classic header CDF\\x01, got {head_bytes[:4]!r}")
    pos = 4

    def ru32() -> int:
        nonlocal pos
        v = struct.unpack_from(">I", head_bytes, pos)[0]
        pos += 4
        return v

    def rstr() -> str:
        nonlocal pos
        n = ru32()
        s = head_bytes[pos : pos + n].decode("ascii", "replace")
        pos += ((n + 3) // 4) * 4
        return s

    sz_map = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}

    def skip_attrs() -> None:
        nonlocal pos
        tag, n = ru32(), ru32()
        if tag == 0:
            return
        for _ in range(n):
            _ = rstr()
            t = ru32()
            c = ru32()
            pos += ((c * sz_map[t] + 3) // 4) * 4

    _numrecs = ru32()
    tag, ndims = ru32(), ru32()
    if tag == 10:
        for _ in range(ndims):
            _ = rstr()
            _ = ru32()
    skip_attrs()
    tag, nvars = ru32(), ru32()
    if tag != 11:
        raise ValueError("Missing NC_VARIABLE section in NetCDF-3 header")
    for _ in range(nvars):
        _vname = rstr()
        vrank = ru32()
        for _ in range(vrank):
            _ = ru32()
        skip_attrs()
        _vtype = ru32()
        _vsize = ru32()
        vbegin = ru32()
        if vrank == 4:
            return vbegin
    raise ValueError("No 4D variable found in NetCDF-3 header")


def stream_nas_ecco2_var(url: str, depth_indices: Sequence[int], retries: int = 4) -> np.ndarray:
    """
    Stream a NASA NAS ECCO2 Cube92 NetCDF-3 file sequentially and extract only the requested
    depth indices (stopping right after max(depth_indices) without writing 207 MB to disk).
    """
    slab_bytes = 720 * 1440 * 4
    max_k = max(depth_indices)
    want = {k: i for i, k in enumerate(depth_indices)}

    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            out = np.empty((len(depth_indices), 720, 1440), dtype=np.float32)
            req = urllib.request.Request(url, headers={"User-Agent": "foss-earth-gmoc/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                head = bytearray()
                while len(head) < 16384:
                    chunk = resp.read(16384 - len(head))
                    if not chunk:
                        break
                    head.extend(chunk)
                begin_off = parse_nc3_4d_data_offset(bytes(head))
                carry = memoryview(head)[begin_off:].tobytes()

                for k in range(max_k + 1):
                    buf = bytearray(carry)
                    carry = b""
                    while len(buf) < slab_bytes:
                        need = slab_bytes - len(buf)
                        chunk = resp.read(min(262144, need))
                        if not chunk:
                            raise EOFError(f"Unexpected EOF at slab {k} ({len(buf)}/{slab_bytes})")
                        buf.extend(chunk)
                    if len(buf) > slab_bytes:
                        carry = bytes(buf[slab_bytes:])
                        del buf[slab_bytes:]
                    if k in want:
                        arr = np.frombuffer(buf, dtype=">f4").reshape(720, 1440).astype(np.float32)
                        arr = np.where((np.abs(arr) > 1e10) | ~np.isfinite(arr), np.nan, arr)
                        out[want[k]] = arr
            dt = max(0.01, time.time() - t0)
            mb = (begin_off + (max_k + 1) * slab_bytes) / 1e6
            print(f"[ecco2-nas] {url.rsplit('/', 1)[-1]} ({mb:.1f} MB in {dt:.1f}s = {mb / dt:.1f} MB/s)", flush=True)
            return out
        except Exception as exc:
            if attempt >= retries:
                raise
            wait_s = min(8.0, 1.5 * attempt)
            print(f"[ecco2-nas] Retry {attempt}/{retries} for {url.rsplit('/', 1)[-1]}: {exc} (wait {wait_s:.1f}s)", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to stream {url}")


def fetch_nas_ecco2_snapshots(
    dates: Sequence[str],
    depth_indices: Sequence[int],
    cache_dir: Optional[Path],
    workers: int = 2,
) -> List[Dict[str, np.ndarray]]:
    """Download (or load cached `.npz`) 8-depth ECCO2 Cube92 slabs for each YYYYMMDD snapshot."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    snapshots: List[Dict[str, np.ndarray]] = []
    for datestr in dates:
        cache_file = cache_dir / f"ecco2-{datestr}.npz" if cache_dir is not None else None
        if cache_file is not None and cache_file.exists():
            print(f"[ecco2-nas] Cache hit: {cache_file}", flush=True)
            loaded = np.load(cache_file)
            snapshots.append({v: loaded[v] for v in ("UVEL", "VVEL", "THETA", "SALT")})
            continue

        def fetch_one(var: str) -> Tuple[str, np.ndarray]:
            url = f"{NAS_ECCO2_BASE_URL}/{var}.nc/{var}.1440x720x50.{datestr}.nc"
            return var, stream_nas_ecco2_var(url, depth_indices)

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = dict(pool.map(fetch_one, ("UVEL", "VVEL", "THETA", "SALT")))
        else:
            results = dict(fetch_one(v) for v in ("UVEL", "VVEL", "THETA", "SALT"))

        if cache_file is not None:
            tmp_path = cache_file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_path, **results)
            tmp_path.replace(cache_file)
        snapshots.append(results)
    return snapshots


def load_ecco_dataset(source: str, input_dir: Optional[str], year: int, max_timesteps: int):
    """
    Load NASA ECCO2 Cube92 or ECCO V4r4 velocity/temperature/salinity grids via xarray
    (and optionally NASA PO.DAAC `earthaccess` when `--input` is omitted for `eccov4r4`).
    """
    try:
        import xarray as xr
    except ImportError as exc:
        raise SystemExit("xarray is required for ECCO ingestion: pip install -r pipeline/requirements.txt") from exc

    if source == "eccov4r4" and not input_dir:
        try:
            import earthaccess
        except ImportError as exc:
            raise SystemExit(
                "Install earthaccess or pass --input <local_dir> for ECCO V4r4."
            ) from exc
        earthaccess.login()
        vel_granules = earthaccess.search_data(
            short_name="ECCO_L4_OCEAN_VEL_05DEG_MONTHLY_V4R4",
            temporal=(f"{year}-01-01", f"{year}-12-31"),
        )
        ts_granules = earthaccess.search_data(
            short_name="ECCO_L4_TEMP_SALINITY_05DEG_MONTHLY_V4R4",
            temporal=(f"{year}-01-01", f"{year}-12-31"),
        )
        vel_files = earthaccess.open(vel_granules[:max_timesteps])
        ts_files = earthaccess.open(ts_granules[:max_timesteps])
        ds_vel = xr.open_mfdataset(vel_files, combine="by_coords")
        ds_ts = xr.open_mfdataset(ts_files, combine="by_coords")
        return xr.merge([ds_vel, ds_ts], compat="override")

    if not input_dir:
        raise SystemExit(f"--input <path> is required for --source {source}.")

    root = Path(input_dir)
    if root.suffix == ".zarr" or (root / ".zmetadata").exists():
        return xr.open_zarr(root)
    files = sorted(list(root.glob("*.nc")) + list(root.glob("*.nc4")))
    if not files:
        raise SystemExit(f"No .nc / .nc4 / .zarr files found in {root}.")
    return xr.open_mfdataset([str(p) for p in files], combine="by_coords")


def pick_var(ds, candidates: Sequence[str]) -> str:
    for name in candidates:
        if name in ds.data_vars or name in ds.coords:
            return name
    raise KeyError(f"Could not find any of {candidates} in dataset variables {list(ds.data_vars)}.")


def build_smoke_grids(
    spec: DepthSpec,
    timesteps: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Tiny offline analytic grid used purely to validate Python binary compatibility."""
    lon = np.linspace(-179.5, 179.5, 360)
    lat = np.linspace(-89.5, 89.5, 180)
    lon2d, lat2d = np.meshgrid(lon, lat)
    timestamps = [f"2023-{m + 1:02d}-15" for m in range(timesteps)]
    slices = []
    for t in range(timesteps):
        phase = (t / max(1, timesteps)) * 2.0 * math.pi
        wet = (np.abs(lat2d) < 70.0) & (~((lon2d > -100) & (lon2d < -80) & (lat2d > 25) & (lat2d < 50)))
        if spec.depth_meters >= 3000:
            wet = wet & (np.abs(lat2d) < 48.0) & (np.abs(lon2d) > 25.0)
        u = np.where(wet, 0.4 * np.cos(np.deg2rad(lat2d) * 3.0 + phase), np.nan)
        v = np.where(wet, 0.2 * np.sin(np.deg2rad(lon2d) * 2.0 - phase), np.nan)
        temp = np.where(wet, 24.0 * np.cos(np.deg2rad(lat2d)) * math.exp(-spec.depth_meters / 800.0), np.nan)
        sal = np.where(wet, 35.0 + 0.8 * np.sin(np.deg2rad(lon2d)), np.nan)
        slices.append((u, v, temp, sal))
    return lon, lat, timestamps, slices


def build_tiles_for_depth(
    spec: DepthSpec,
    max_zoom: int,
    src_lon: np.ndarray,
    src_lat: np.ndarray,
    time_slices: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    scalar_bits: int = 8,
) -> Tuple[List[Tuple[int, int, int, int, bytes, float, float, float]], int]:
    records: List[Tuple[int, int, int, int, bytes, float, float, float]] = []
    total_slots = 0

    for z in range(max_zoom + 1):
        tx = 2 << z
        ty = 1 << z
        global_w = tx * TILE_INTERIOR
        global_h = ty * TILE_INTERIOR

        for t, (u_src, v_src, t_src, s_src) in enumerate(time_slices):
            # Enforce consistent 3D ocean wet mask across U, V, T, S
            # (ECCO2 stores 0.0 for land velocity and FillValue for land THETA/SALT)
            wet_src = (
                np.isfinite(u_src)
                & np.isfinite(v_src)
                & np.isfinite(t_src)
                & np.isfinite(s_src)
                & (np.abs(u_src) < 1e10)
                & (np.abs(v_src) < 1e10)
                & (np.abs(t_src) < 1e10)
                & (np.abs(s_src) < 1e10)
            )
            u_clean = np.where(wet_src, u_src, np.nan)
            v_clean = np.where(wet_src, v_src, np.nan)
            t_clean = np.where(wet_src, t_src, np.nan)
            s_clean = np.where(wet_src, s_src, np.nan)

            u_g = area_resample_equirect(src_lon, src_lat, u_clean, global_h, global_w)
            v_g = area_resample_equirect(src_lon, src_lat, v_clean, global_h, global_w)
            temp_g = area_resample_equirect(src_lon, src_lat, t_clean, global_h, global_w)
            sal_g = area_resample_equirect(src_lon, src_lat, s_clean, global_h, global_w)
            wet_g = np.isfinite(u_g) & np.isfinite(v_g) & np.isfinite(temp_g) & np.isfinite(sal_g)

            def pad_apron(arr: np.ndarray) -> np.ndarray:
                h_pad = np.concatenate((arr[:, -TILE_APRON:], arr, arr[:, :TILE_APRON]), axis=1)
                return np.concatenate((h_pad[:TILE_APRON, :], h_pad, h_pad[-TILE_APRON:, :]), axis=0)

            u_p = pad_apron(u_g)
            v_p = pad_apron(v_g)
            t_p = pad_apron(temp_g)
            s_p = pad_apron(sal_g)
            w_p = pad_apron(wet_g)

            for y in range(ty):
                y0 = y * TILE_INTERIOR
                y1 = y0 + TILE_SIZE
                for x in range(tx):
                    total_slots += 1
                    x0 = x * TILE_INTERIOR
                    x1 = x0 + TILE_SIZE
                    w_tile = w_p[y0:y1, x0:x1]
                    if not np.any(w_tile):
                        continue
                    rgba, wet_count, mean_spd, max_spd = quantize_tile_rgba(
                        u_p[y0:y1, x0:x1],
                        v_p[y0:y1, x0:x1],
                        t_p[y0:y1, x0:x1],
                        s_p[y0:y1, x0:x1],
                        w_tile,
                        spec,
                        scalar_bits=scalar_bits,
                    )
                    if wet_count == 0:
                        continue
                    blob = compress_deflate_raw(paeth_encode_planar(rgba))
                    records.append((t, z, x, y, blob, wet_count / float(TILE_SIZE * TILE_SIZE), mean_spd, max_spd))

    return records, total_slots


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build static `.gmocpack` v1 archives from NASA ECCO2 / ECCO V4r4.")
    parser.add_argument("--source", choices=("ecco2-nas", "ecco2", "eccov4r4", "smoke"), required=True)
    parser.add_argument("--input", help="Local directory containing NetCDF (.nc/.nc4) or Zarr dataset")
    parser.add_argument("--out", required=True, help="Output directory for manifest.json and .gmocpack files")
    parser.add_argument("--year", type=int, default=2017, help="Year to query when fetching ECCO V4r4 via earthaccess")
    parser.add_argument("--max-zoom", type=int, default=3, help="Finest quadtree zoom level (0..4, default 3)")
    parser.add_argument(
        "--deep-max-zoom",
        type=int,
        default=None,
        help="Optional lower maxZoom for abyssal depths >= 2500 m (e.g. 2 to stay under 65 MB)",
    )
    parser.add_argument(
        "--scalar-bits",
        type=int,
        default=8,
        choices=(6, 7, 8),
        help="Bit precision for T/S channels (6..8; velocities always stay full 8-bit signed-sqrt)",
    )
    parser.add_argument("--timesteps", type=int, default=12, help="Number of timesteps to ingest (default 12)")
    parser.add_argument(
        "--dates",
        help="Comma-separated YYYYMMDD dates for --source ecco2-nas (default: 12 monthly 2018 snapshots)",
    )
    parser.add_argument("--cache-dir", help="Optional directory to cache extracted 8-depth .npz slabs for ecco2-nas")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent HTTP streams for ecco2-nas (default 2)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = None
    nas_snapshots: Optional[List[Dict[str, np.ndarray]]] = None
    src_lon = np.arange(1440, dtype=np.float64) * 0.25 + 0.125
    src_lat = np.arange(720, dtype=np.float64) * 0.25 - 89.875

    if args.source == "ecco2-nas":
        dates = (
            [d.strip() for d in args.dates.split(",") if d.strip()]
            if args.dates
            else list(DEFAULT_NAS_ECCO2_DATES[: args.timesteps])
        )
        depth_indices = [int(np.argmin(np.abs(ECCO2_DEPTH_T - spec.depth_meters))) for spec in CURATED_DEPTHS]
        print(
            "[build_ecco_gmoc] Streaming NASA NAS ECCO2 Cube92 (cs_510, 0.25 deg) for "
            f"{len(dates)} snapshots across 8 depths: "
            + ", ".join(f"{int(spec.depth_meters)}m(k={k}:{ECCO2_DEPTH_T[k]:.1f}m)" for spec, k in zip(CURATED_DEPTHS, depth_indices)),
            flush=True,
        )
        cache_path = Path(args.cache_dir) if args.cache_dir else None
        nas_snapshots = fetch_nas_ecco2_snapshots(dates, depth_indices, cache_path, workers=max(1, args.workers))
        timestamps = [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in dates]
    elif args.source != "smoke":
        ds = load_ecco_dataset(args.source, args.input, args.year, args.timesteps)
        u_name = pick_var(ds, ("EVEL", "UVEL", "uvel", "uo"))
        v_name = pick_var(ds, ("NVEL", "VVEL", "vvel", "vo"))
        t_name = pick_var(ds, ("THETA", "theta", "to", "TEMP"))
        s_name = pick_var(ds, ("SALT", "salt", "so", "SALINITY"))
        lon_name = pick_var(ds, ("longitude", "LONGITUDE_T", "lon", "XC"))
        lat_name = pick_var(ds, ("latitude", "LATITUDE_T", "lat", "YC"))
        z_name = pick_var(ds, ("Z", "DEPTH_T", "depth", "lev"))
        time_name = pick_var(ds, ("time", "TIME", "t"))

        src_lon = np.asarray(ds[lon_name].values, dtype=np.float64)
        src_lat = np.asarray(ds[lat_name].values, dtype=np.float64)
        z_vals = np.abs(np.asarray(ds[z_name].values, dtype=np.float64))
        raw_times = ds[time_name].values[: args.timesteps]
        timestamps = [str(ts)[:10] for ts in raw_times]
    else:
        timestamps = [f"2023-{m + 1:02d}-15" for m in range(args.timesteps)]

    manifest_depths: List[Dict[str, object]] = []
    grand_total_bytes = 0

    for depth_idx, spec in enumerate(CURATED_DEPTHS):
        slab_max_zoom = (
            min(args.max_zoom, args.deep_max_zoom)
            if args.deep_max_zoom is not None and spec.depth_meters >= 2500.0
            else args.max_zoom
        )
        if args.source == "smoke":
            src_lon, src_lat, timestamps, slices = build_smoke_grids(spec, args.timesteps)
        elif args.source == "ecco2-nas":
            assert nas_snapshots is not None
            slices = [
                (
                    snap["UVEL"][depth_idx].astype(np.float64),
                    snap["VVEL"][depth_idx].astype(np.float64),
                    snap["THETA"][depth_idx].astype(np.float64),
                    snap["SALT"][depth_idx].astype(np.float64),
                )
                for snap in nas_snapshots
            ]
        else:
            z_idx = int(np.argmin(np.abs(z_vals - spec.depth_meters)))
            slices = []
            for t in range(len(timestamps)):
                u_arr = np.asarray(ds[u_name].isel({time_name: t, z_name: z_idx}).values, dtype=np.float64)
                v_arr = np.asarray(ds[v_name].isel({time_name: t, z_name: z_idx}).values, dtype=np.float64)
                t_arr = np.asarray(ds[t_name].isel({time_name: t, z_name: z_idx}).values, dtype=np.float64)
                s_arr = np.asarray(ds[s_name].isel({time_name: t, z_name: z_idx}).values, dtype=np.float64)
                slices.append((u_arr, v_arr, t_arr, s_arr))

        records, total_slots = build_tiles_for_depth(
            spec,
            slab_max_zoom,
            src_lon,
            src_lat,
            slices,
            scalar_bits=args.scalar_bits,
        )
        filename = f"depth-{int(round(spec.depth_meters)):04d}m.gmocpack"
        pack_path = out_dir / filename
        byte_len, sha256 = write_gmocpack(pack_path, spec, slab_max_zoom, len(timestamps), records)
        grand_total_bytes += byte_len
        pruned_pct = ((total_slots - len(records)) / max(1, total_slots)) * 100.0
        print(
            f"[build_ecco_gmoc] {filename} (z<= {slab_max_zoom}): {byte_len / (1024.0 * 1024.0):.2f} MB "
            f"({len(records)}/{total_slots} wet tiles, {pruned_pct:.1f}% pruned)",
            flush=True,
        )

        manifest_depths.append(
            {
                "depthMeters": spec.depth_meters,
                "label": spec.label,
                "packUrl": f"./{filename}",
                "vMax": spec.v_max,
                "tRange": {"min": spec.t_min, "max": spec.t_max},
                "sRange": {"min": spec.s_min, "max": spec.s_max},
                "maxZoom": slab_max_zoom,
                "byteLength": byte_len,
                "wetTileCount": len(records),
                "totalTileCount": total_slots,
                "sha256": sha256,
            }
        )

    source_titles = {
        "ecco2-nas": (
            "NASA ECCO2 Cube92 Global Ocean Circulation (2018)",
            "NASA ECCO2 Cube92 (cs_510, 0.25°, 50-level MITgcm, NAS ECCO Portal)",
        ),
        "ecco2": ("NASA ECCO2 Cube92 Global Ocean Circulation", "NASA ECCO2 Cube92 (0.25°, MITgcm)"),
        "eccov4r4": ("NASA ECCO V4r4 Global Ocean Circulation", "NASA ECCO V4r4 (0.5°, PO.DAAC / MITgcm)"),
        "smoke": ("GMOC Python Pipeline Smoke Fixture", "Offline Smoke Test"),
    }
    title, source_name = source_titles[args.source]

    manifest = {
        "schemaVersion": 1,
        "datasetId": f"{args.source}-gmoc-v1-z{args.max_zoom}-t{len(timestamps)}",
        "title": title,
        "source": source_name,
        "attribution": "Ocean velocity, temperature & salinity derived from NASA ECCO2 Cube92 (MITgcm / NASA NAS ECCO Portal).",
        "generatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "tileSize": TILE_SIZE,
        "apron": TILE_APRON,
        "maxZoom": args.max_zoom,
        "timestamps": timestamps,
        "periodicLoop": True,
        "depths": manifest_depths,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[build_ecco_gmoc] Wrote {manifest_path} ({grand_total_bytes / (1024 * 1024):.2f} MB total).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
