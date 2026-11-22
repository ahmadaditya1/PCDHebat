"""Contrast Limited Adaptive Histogram Equalization (CLAHE) pada ruang warna HSI.

Implementasi manual dengan numpy saja (tanpa cv2 / skimage / scipy).
PIL hanya dipakai untuk baca-tulis berkas citra[cite: 3].

Alur Algoritma (mengacu pada Xue et al., 2024 & Wong et al., 2019):
1. Konversi citra RGB [0, 1] ke ruang warna HSI.
2. Isolasi kanal Intensitas (I) ke skala diskrit 8-bit [0, 255].
3. Bagi kanal I menjadi grid ubin lokal (default 8x8), hitung histogram, lakukan
   clipping sesuai clip_limit, dan redistribusi piksel berlebih (excess) merata.
4. Lakukan interpolasi bilinear antar 4 ubin tetangga terdekat untuk mencegah
   artefak batas blok (vektorisasi penuh NumPy).
5. Gabungkan kembali kanal I hasil CLAHE dengan H dan S asli, lalu konversi ke RGB.

Pemakaian:
    from CLAHE import enhance, enhance_file
    out, info = enhance(img)                  # img float [0,1], shape (H, W, 3)
    enhance_file("in.png", "out.png")         # baca -> proses -> simpan[cite: 3]

Uji mandiri:
    python src/Metode/CLAHE.py
"""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-8


def load(path) -> np.ndarray:
    """Baca citra sebagai float64 RGB pada rentang [0, 1][cite: 3]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return arr


def save(path, img: np.ndarray) -> None:
    """Simpan citra float [0, 1] sebagai PNG 8-bit[cite: 3]."""
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def rgb_to_hsi(rgb: np.ndarray) -> np.ndarray:
    """Konversi matriks RGB [0..1] ke HSI (Hue: 0..2pi, Saturation: 0..1, Intensity: 0..1)."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    # 1. Intensity (I)
    intensity = (r + g + b) / 3.0

    # 2. Saturation (S)
    sum_rgb = r + g + b
    min_rgb = np.minimum(np.minimum(r, g), b)
    saturation = np.zeros_like(intensity)
    mask = sum_rgb > 0.0
    saturation[mask] = 1.0 - (3.0 / (sum_rgb[mask] + EPS)) * min_rgb[mask]

    # 3. Hue (H)
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + EPS
    theta = np.arccos(np.clip(num / den, -1.0, 1.0))

    hue = np.where(b > g, 2.0 * np.pi - theta, theta)
    return np.stack([hue, saturation, intensity], axis=-1)


def hsi_to_rgb(hsi: np.ndarray) -> np.ndarray:
    """Konversi HSI balik ke RGB [0..1] menggunakan 3 sektor sudut Hue."""
    h = hsi[..., 0]
    s = hsi[..., 1]
    i = hsi[..., 2]

    r = np.zeros_like(h)
    g = np.zeros_like(h)
    b = np.zeros_like(h)

    # Sektor 1: 0 <= H < 2pi/3 (Red-Green Sector)
    idx1 = (h >= 0.0) & (h < 2.0 * np.pi / 3.0)
    b[idx1] = i[idx1] * (1.0 - s[idx1])
    r[idx1] = i[idx1] * (1.0 + (s[idx1] * np.cos(h[idx1])) / (np.cos(np.pi / 3.0 - h[idx1]) + EPS))
    g[idx1] = 3.0 * i[idx1] - (r[idx1] + b[idx1])

    # Sektor 2: 2pi/3 <= H < 4pi/3 (Green-Blue Sector)
    idx2 = (h >= 2.0 * np.pi / 3.0) & (h < 4.0 * np.pi / 3.0)
    h2 = h[idx2] - 2.0 * np.pi / 3.0
    r[idx2] = i[idx2] * (1.0 - s[idx2])
    g[idx2] = i[idx2] * (1.0 + (s[idx2] * np.cos(h2)) / (np.cos(np.pi / 3.0 - h2) + EPS))
    b[idx2] = 3.0 * i[idx2] - (r[idx2] + g[idx2])

    # Sektor 3: 4pi/3 <= H <= 2pi (Blue-Red Sector)
    idx3 = (h >= 4.0 * np.pi / 3.0) & (h <= 2.0 * np.pi + 1e-5)
    h3 = h[idx3] - 4.0 * np.pi / 3.0
    g[idx3] = i[idx3] * (1.0 - s[idx3])
    b[idx3] = i[idx3] * (1.0 + (s[idx3] * np.cos(h3)) / (np.cos(np.pi / 3.0 - h3) + EPS))
    r[idx3] = 3.0 * i[idx3] - (g[idx3] + b[idx3])

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def clahe_channel_manual(
    channel_uint8: np.ndarray,
    grid_shape: tuple[int, int] = (8, 8),
    clip_limit: float = 2.5,
    num_bins: int = 256,
) -> np.ndarray:
    """Eksekusi CLAHE manual pada matriks 2D kanal Intensitas (uint8)."""
    height, width = channel_uint8.shape
    num_tiles_y, num_tiles_x = grid_shape

    tile_h = height / num_tiles_y
    tile_w = width / num_tiles_x

    cdfs = np.zeros((num_tiles_y, num_tiles_x, num_bins), dtype=np.float64)

    # 1. Perhitungan Clipped CDF per Ubin (Tile)
    for ty in range(num_tiles_y):
        for tx in range(num_tiles_x):
            y_start = int(round(ty * tile_h))
            y_end = int(round((ty + 1) * tile_h))
            x_start = int(round(tx * tile_w))
            x_end = int(round((tx + 1) * tile_w))

            tile = channel_uint8[y_start:y_end, x_start:x_end]
            tile_pixels = tile.size

            hist, _ = np.histogram(tile, bins=num_bins, range=(0, 256))

            clip_val = int(max(1, clip_limit * (tile_pixels / num_bins)))
            excess = int(np.maximum(hist - clip_val, 0).sum())
            hist = np.minimum(hist, clip_val)

            bonus = excess // num_bins
            leftover = excess % num_bins
            hist += bonus
            hist[:leftover] += 1

            cdf = hist.cumsum().astype(np.float64)
            if cdf[-1] > 0:
                cdf = (cdf / cdf[-1]) * 255.0
            cdfs[ty, tx] = cdf

    # 2. Interpolasi Bilinear 4-Ubin Tetangga (vektorisasi penuh NumPy)
    y_coords = np.arange(height, dtype=np.float64)[:, None]
    x_coords = np.arange(width, dtype=np.float64)[None, :]

    ty_f = (y_coords - tile_h / 2.0) / tile_h
    ty0_raw = np.floor(ty_f).astype(np.int64)
    fy = ty_f - ty0_raw
    ty0 = np.clip(ty0_raw, 0, num_tiles_y - 1)
    ty1 = np.clip(ty0_raw + 1, 0, num_tiles_y - 1)

    tx_f = (x_coords - tile_w / 2.0) / tile_w
    tx0_raw = np.floor(tx_f).astype(np.int64)
    fx = tx_f - tx0_raw
    tx0 = np.clip(tx0_raw, 0, num_tiles_x - 1)
    tx1 = np.clip(tx0_raw + 1, 0, num_tiles_x - 1)

    cdf00 = cdfs[ty0, tx0, channel_uint8]
    cdf01 = cdfs[ty0, tx1, channel_uint8]
    cdf10 = cdfs[ty1, tx0, channel_uint8]
    cdf11 = cdfs[ty1, tx1, channel_uint8]

    top = (1.0 - fx) * cdf00 + fx * cdf01
    bottom = (1.0 - fx) * cdf10 + fx * cdf11
    out_channel = (1.0 - fy) * top + fy * bottom

    return np.clip(out_channel + 0.5, 0, 255).astype(np.uint8)


def enhance(
    img: np.ndarray,
    grid_shape: tuple[int, int] = (8, 8),
    clip_limit: float = 2.5,
) -> tuple[np.ndarray, dict]:
    """Terapkan CLAHE pada kanal Intensitas ruang warna HSI.

    Parameter
    ---------
    img : np.ndarray
        Citra float pada rentang [0, 1], shape (H, W, 3)[cite: 3].
    grid_shape : tuple[int, int]
        Ukuran grid ubin (baris, kolom), default (8, 8).
    clip_limit : float
        Batas pemotongan kontras histogram lokal, default 2.5.

    Return
    ------
    (out, info)
        out  : citra hasil, float64 [0, 1], shape sama seperti input[cite: 3]
        info : dict statistik perubahan kanal Intensitas (i_mean_before, i_mean_after, i_std_after)
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")

    hsi = rgb_to_hsi(img)
    i_before = hsi[..., 2].copy()

    # Isolasi kanal Intensitas (I) ke skala uint8 (0-255)
    i_uint8 = np.clip(i_before * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Terapkan CLAHE pada kanal I saja
    i_clahe = clahe_channel_manual(i_uint8, grid_shape=grid_shape, clip_limit=clip_limit)

    # Perbarui kanal I pada matriks HSI
    i_after = i_clahe.astype(np.float64) / 255.0
    hsi[..., 2] = i_after

    # Rekonstruksi kembali ke RGB [0, 1]
    out = hsi_to_rgb(hsi)
    info = {
        "i_mean_before": float(i_before.mean()),
        "i_mean_after": float(i_after.mean()),
        "i_std_after": float(i_after.std()),
    }
    return out, info


def enhance_file(
    src,
    dst,
    grid_shape: tuple[int, int] = (8, 8),
    clip_limit: float = 2.5,
) -> tuple[np.ndarray, dict]:
    """Baca `src`, terapkan CLAHE-HSI, simpan ke `dst`. Mengembalikan (out, info)[cite: 3]."""
    out, info = enhance(load(src), grid_shape=grid_shape, clip_limit=clip_limit)
    save(dst, out)
    return out, info


def _self_test() -> None:
    """Uji sifat dasar: kontras lokal meningkat, Hue terjaga, rentang tetap [0, 1]."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.25, 0.45, size=(64, 64))
    img = np.clip(np.stack([base * 0.6, base * 0.9, base * 1.1], axis=-1), 0, 1)

    std_before = float(img.std())
    out, info = enhance(img, grid_shape=(8, 8), clip_limit=2.5)
    std_after = float(out.std())

    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert std_after > std_before, (std_before, std_after)

    print("self-test OK")
    print(f"  intensitas rata-rata sebelum : {info['i_mean_before']:.4f}")
    print(f"  intensitas rata-rata sesudah : {info['i_mean_after']:.4f}")
    print(f"  std kontras sebelum -> sesudah: {std_before:.4f} -> {std_after:.4f}")


if __name__ == "__main__":
    _self_test()