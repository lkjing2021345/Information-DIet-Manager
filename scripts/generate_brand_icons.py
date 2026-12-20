"""Deterministic pure-Python brand icon & multi-resolution ICO generator for IDM.

Renders optically-sized Spatial Liquid Glass icons using 4x supersampled signed
distance fields (superellipse squircle + specular glass rim + 3 concentric
cognitive metabolism arcs + warm gold serendipity spark) using only the Python
standard library (`math`, `struct`, `zlib`).

Outputs:
- chrome-extension/icons/icon-{16,32,48,128}.png
- frontend/public/favicon.ico (16x16, 32x32)
- assets/idm-app.ico (16x16, 32x32, 48x48, 128x128)
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import zlib
from typing import Iterable, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RGBA = Tuple[float, float, float, float]


def _clamp01(v: float) -> float:
    if v <= 0.0:
        return 0.0
    if v >= 1.0:
        return 1.0
    return v


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_rgb(c1: Tuple[float, float, float], c2: Tuple[float, float, float], t: float) -> Tuple[float, float, float]:
    t = _clamp01(t)
    return (
        _lerp(c1[0], c2[0], t),
        _lerp(c1[1], c2[1], t),
        _lerp(c1[2], c2[2], t),
    )


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def _blend_over(dst: Tuple[float, float, float, float], src_rgb: Tuple[float, float, float], src_a: float) -> Tuple[float, float, float, float]:
    sa = _clamp01(src_a)
    if sa <= 1e-5:
        return dst
    dr, dg, db, da = dst
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
    inv = 1.0 - sa
    out_r = (src_rgb[0] * sa + dr * da * inv) / out_a
    out_g = (src_rgb[1] * sa + dg * da * inv) / out_a
    out_b = (src_rgb[2] * sa + db * da * inv) / out_a
    return (out_r, out_g, out_b, out_a)


def _arc_distance(
    nx: float,
    ny: float,
    radius: float,
    start_deg: float,
    sweep_deg: float,
) -> Tuple[float, float]:
    """Return (distance_to_arc_centerline, normalized_progress_0_to_1)."""
    r = math.hypot(nx, ny)
    # Angle clockwise from 12 o'clock (-Y is up in screen coordinates)
    angle_cw = (math.degrees(math.atan2(nx, -ny)) + 360.0) % 360.0
    rel = (angle_cw - start_deg) % 360.0
    if rel <= sweep_deg:
        return abs(r - radius), (rel / max(sweep_deg, 1e-6))
    # Distance to nearer rounded endpoint cap
    a0 = math.radians(start_deg)
    a1 = math.radians(start_deg + sweep_deg)
    p0x, p0y = radius * math.sin(a0), -radius * math.cos(a0)
    p1x, p1y = radius * math.sin(a1), -radius * math.cos(a1)
    d0 = math.hypot(nx - p0x, ny - p0y)
    d1 = math.hypot(nx - p1x, ny - p1y)
    if d0 <= d1:
        return d0, 0.0
    return d1, 1.0


def _sample_icon_pixel(nx: float, ny: float, size: int) -> Tuple[float, float, float, float]:
    """Sample normalized coordinates nx, ny in [-1.0, 1.0] (y down)."""
    aa = 1.6 / max(size * 2.0, 16.0)

    # 1. Continuous superellipse squircle mask: (|x|/R)^p + (|y|/R)^p <= 1
    sq_r = 0.90 if size >= 32 else 0.93
    exp_p = 4.4
    qx = abs(nx) / sq_r
    qy = abs(ny) / sq_r
    # Approximate radial signed distance to superellipse boundary
    super_norm = (qx ** exp_p + qy ** exp_p) ** (1.0 / exp_p)
    sdf_bg = (super_norm - 1.0) * sq_r
    bg_alpha = 1.0 - _smoothstep(-aa, aa, sdf_bg)
    if bg_alpha <= 1e-5:
        return (0.0, 0.0, 0.0, 0.0)

    # 2. Deep Spatial Liquid Glass background gradient + ambient glow
    diag_t = _clamp01((nx * 0.55 + ny * 0.85 + 1.1) / 2.2)
    base_rgb = _lerp_rgb((0.039, 0.082, 0.173), (0.075, 0.165, 0.306), diag_t)

    # Subtle cyan-emerald ambient nebula near upper-right
    glow_dist = math.hypot(nx - 0.18, ny + 0.22)
    glow_t = max(0.0, 1.0 - glow_dist / 0.95) ** 2.0
    base_rgb = _lerp_rgb(base_rgb, (0.075, 0.295, 0.380), glow_t * 0.34)

    pixel: Tuple[float, float, float, float] = (base_rgb[0], base_rgb[1], base_rgb[2], bg_alpha)

    # 3. Specular Liquid Glass inner border highlight (stronger top-left)
    border_w = 0.036 if size >= 48 else 0.052
    ring_band = (1.0 - _smoothstep(-aa, aa, sdf_bg)) * _smoothstep(-(border_w + aa), -border_w + aa, sdf_bg)
    rim_light = _clamp01((-nx * 0.62 - ny * 0.78 + 1.0) * 0.55)
    rim_alpha = ring_band * (0.10 + 0.28 * rim_light) * bg_alpha
    pixel = _blend_over(pixel, (0.78, 0.93, 1.0), rim_alpha)

    # 4. Optically-sized Cognitive Metabolism Rings
    if size <= 20:
        # Ultra-crisp 2-ring + gold core optical variant for 16x16 tray/toolbar
        rings = (
            # (radius, half_thickness, start_deg, sweep_deg, start_rgb, end_rgb)
            (0.60, 0.115, 0.0, 260.0, (0.063, 0.725, 0.506), (0.204, 0.827, 0.600)),
            (0.35, 0.100, 0.0, 210.0, (0.220, 0.741, 0.973), (0.404, 0.910, 0.976)),
        )
        spark_r = 0.145
    else:
        # Full 3-ring Cognitive Metabolism Studio emblem (32x32, 48x48, 128x128)
        rings = (
            # Outer: Deep Digestion (Emerald -> Mint)
            (0.65, 0.068, 0.0, 262.0, (0.063, 0.725, 0.506), (0.255, 0.890, 0.665)),
            # Middle: Focus Calm (Sky Cyan -> Ice)
            (0.47, 0.064, 0.0, 214.0, (0.157, 0.686, 0.969), (0.443, 0.922, 0.988)),
            # Inner: Perspective Diversity (Soft Violet -> Lavender)
            (0.29, 0.058, 0.0, 168.0, (0.545, 0.361, 0.965), (0.769, 0.710, 0.992)),
        )
        spark_r = 0.115

    r_polar = math.hypot(nx, ny)
    for radius, half_w, start_deg, sweep_deg, c_start, c_end in rings:
        # Subtle dark-glass track circle underneath each ring
        track_d = abs(r_polar - radius) - half_w * 0.88
        track_a = (1.0 - _smoothstep(-aa, aa, track_d)) * 0.22 * bg_alpha
        pixel = _blend_over(pixel, (0.45, 0.62, 0.82), track_a)

        # Active luminous arc with soft halo
        arc_d, prog = _arc_distance(nx, ny, radius, start_deg, sweep_deg)
        arc_rgb = _lerp_rgb(c_start, c_end, prog)
        if size >= 48:
            halo_a = max(0.0, 1.0 - max(0.0, arc_d - half_w) / 0.09) ** 2.2 * 0.20 * bg_alpha
            pixel = _blend_over(pixel, arc_rgb, halo_a)
        stroke_a = (1.0 - _smoothstep(half_w - aa, half_w + aa, arc_d)) * bg_alpha
        pixel = _blend_over(pixel, arc_rgb, stroke_a)

    # 5. Center Warm Gold Serendipity Spark (4-point astroid star on >=32, crisp pearl-gold dot on 16)
    if size <= 20:
        core_d = r_polar - spark_r
        core_a = (1.0 - _smoothstep(-aa, aa, core_d)) * bg_alpha
        core_rgb = _lerp_rgb((1.0, 0.96, 0.78), (0.984, 0.749, 0.141), _clamp01(r_polar / max(spark_r, 1e-4)))
        pixel = _blend_over(pixel, core_rgb, core_a)
    else:
        ax = abs(nx) / spark_r
        ay = abs(ny) / spark_r
        star_norm = (ax ** 0.62 + ay ** 0.62) ** (1.0 / 0.62)
        star_sdf = (star_norm - 1.0) * spark_r
        glow_a = max(0.0, 1.0 - r_polar / (spark_r * 2.1)) ** 2.0 * 0.32 * bg_alpha
        pixel = _blend_over(pixel, (0.988, 0.780, 0.220), glow_a)
        star_a = (1.0 - _smoothstep(-aa * 0.9, aa * 0.9, star_sdf)) * bg_alpha
        star_rgb = _lerp_rgb((1.0, 0.98, 0.86), (0.984, 0.733, 0.137), _clamp01(star_norm * 0.85))
        pixel = _blend_over(pixel, star_rgb, star_a)

    return pixel


def render_icon_rgba(size: int, supersample: int = 4) -> bytes:
    """Render a `size x size` straight-RGBA byte buffer with `supersample x supersample` MSAA."""
    out = bytearray(size * size * 4)
    inv_ss = 1.0 / supersample
    total_samples = float(supersample * supersample)
    inv_half = 2.0 / size

    idx = 0
    for py in range(size):
        for px in range(size):
            acc_r = 0.0
            acc_g = 0.0
            acc_b = 0.0
            acc_a = 0.0
            for sy in range(supersample):
                ny = ((py + (sy + 0.5) * inv_ss) * inv_half) - 1.0
                for sx in range(supersample):
                    nx = ((px + (sx + 0.5) * inv_ss) * inv_half) - 1.0
                    sr, sg, sb, sa = _sample_icon_pixel(nx, ny, size)
                    # Accumulate premultiplied for artifact-free edge anti-aliasing
                    acc_r += sr * sa
                    acc_g += sg * sa
                    acc_b += sb * sa
                    acc_a += sa
            mean_a = acc_a / total_samples
            if mean_a <= 1e-5:
                out[idx : idx + 4] = b"\x00\x00\x00\x00"
            else:
                r8 = int(round(_clamp01((acc_r / total_samples) / mean_a) * 255.0))
                g8 = int(round(_clamp01((acc_g / total_samples) / mean_a) * 255.0))
                b8 = int(round(_clamp01((acc_b / total_samples) / mean_a) * 255.0))
                a8 = int(round(_clamp01(mean_a) * 255.0))
                out[idx] = r8
                out[idx + 1] = g8
                out[idx + 2] = b8
                out[idx + 3] = a8
            idx += 4
    return bytes(out)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgba(width: int, height: int, rgba: bytes) -> bytes:
    stride = width * 4
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        dst_off = y * (stride + 1)
        src_off = y * stride
        raw[dst_off] = 0  # Filter type 0 (None)
        raw[dst_off + 1 : dst_off + 1 + stride] = rgba[src_off : src_off + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def encode_ico_from_pngs(entries: Sequence[Tuple[int, bytes]]) -> bytes:
    """Build a standard Windows Vista+/Win10/11 PNG-compressed multi-resolution .ico file."""
    count = len(entries)
    header = struct.pack("<HHH", 0, 1, count)
    dir_entries: List[bytes] = []
    payloads: List[bytes] = []
    offset = 6 + 16 * count
    for size, png_bytes in entries:
        dim_byte = 0 if size >= 256 else size
        dir_entries.append(
            struct.pack(
                "<BBBBHHII",
                dim_byte,       # bWidth
                dim_byte,       # bHeight
                0,              # bColorCount
                0,              # bReserved
                1,              # wPlanes
                32,             # wBitCount (32-bit RGBA)
                len(png_bytes), # dwBytesInRes
                offset,         # dwImageOffset
            )
        )
        payloads.append(png_bytes)
        offset += len(png_bytes)
    return header + b"".join(dir_entries) + b"".join(payloads)


def generate_all_brand_assets(root: Path = PROJECT_ROOT) -> List[Path]:
    sizes = (16, 32, 48, 128)
    rendered_pngs = {}
    for sz in sizes:
        ss = 6 if sz <= 32 else 4
        rgba = render_icon_rgba(sz, supersample=ss)
        rendered_pngs[sz] = encode_png_rgba(sz, sz, rgba)

    written: List[Path] = []

    ext_icons_dir = root / "chrome-extension" / "icons"
    ext_icons_dir.mkdir(parents=True, exist_ok=True)
    for sz in sizes:
        target = ext_icons_dir / f"icon-{sz}.png"
        target.write_bytes(rendered_pngs[sz])
        written.append(target)

    public_dir = root / "frontend" / "public"
    public_dir.mkdir(parents=True, exist_ok=True)
    favicon_ico = public_dir / "favicon.ico"
    favicon_ico.write_bytes(
        encode_ico_from_pngs([(16, rendered_pngs[16]), (32, rendered_pngs[32])])
    )
    written.append(favicon_ico)

    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    app_ico = assets_dir / "idm-app.ico"
    app_ico.write_bytes(
        encode_ico_from_pngs([(sz, rendered_pngs[sz]) for sz in sizes])
    )
    written.append(app_ico)

    return written


if __name__ == "__main__":
    paths = generate_all_brand_assets()
    for p in paths:
        print(f"Generated {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size} bytes)")
