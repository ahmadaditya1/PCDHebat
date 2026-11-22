"""Standard Gray World (SGW) untuk koreksi color cast citra bawah air.

Implementasi manual dengan numpy saja. Tidak memakai library image processing
(cv2 / skimage / PIL untuk operasi piksel): PIL hanya dipakai untuk baca-tulis
berkas citra, seluruh perhitungan dilakukan di numpy.

Algoritma (Gray World klasik / Buchsbaum):
1. Hitung rata-rata tiap kanal: mu_R, mu_G, mu_B.
2. Rata-rata keseluruhan: mu = (mu_R + mu_G + mu_B) / 3.
3. Gain tiap kanal: k_c = mu / mu_c  (kanal yang lebih gelap mendapat gain > 1).
4. Keluaran: I'_c = clip(I_c * k_c, 0, 1).

Tidak ada varian tambahan (tanpa rescale, tanpa deteksi piksel saturasi), sesuai
permintaan "standard gray world".

Pemakaian:
    from SGW import enhance, enhance_file
    out, gains = enhance(img)                 # img float [0,1], shape (H, W, 3)
    enhance_file("in.png", "out.png")         # baca -> proses -> simpan

Uji mandiri:
    python src/Metode/SGW.py
"""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-6


def load(path) -> np.ndarray:
    """Baca citra sebagai float64 RGB pada rentang [0, 1]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return arr


def save(path, img: np.ndarray) -> None:
    """Simpan citra float [0, 1] sebagai PNG 8-bit."""
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def channel_means(img: np.ndarray) -> np.ndarray:
    """Rata-rata per kanal R, G, B (mengabaikan dimensi spasial)."""
    return img.reshape(-1, img.shape[-1]).mean(axis=0)


def gains_for(img: np.ndarray) -> np.ndarray:
    """Faktor pengali per kanal menurut asumsi gray world."""
    mu = channel_means(img)
    target = float(mu.mean())
    return target / np.maximum(mu, EPS)


def enhance(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Terapkan SGW.

    Parameter
    ---------
    img : np.ndarray
        Citra float pada rentang [0, 1], shape (H, W, 3).

    Return
    ------
    (out, gains)
        out   : citra hasil, float [0, 1], shape sama seperti input
        gains : array (3,) faktor pengali kanal R, G, B
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")

    gains = gains_for(img)
    out = np.clip(img * gains, 0.0, 1.0)
    return out, gains


def enhance_file(src, dst) -> tuple[np.ndarray, np.ndarray]:
    """Baca `src`, terapkan SGW, simpan ke `dst`. Mengembalikan (out, gains)."""
    out, gains = enhance(load(src))
    save(dst, out)
    return out, gains


def _self_test() -> None:
    """Uji sifat dasar: rata-rata kanal jadi seimbang, rentang tetap [0, 1]."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.1, 0.6, size=(32, 32))
    img = np.stack([base * 0.35, base * 0.95, base * 1.25], axis=-1)  # kebiruan
    img = np.clip(img, 0, 1)

    before = channel_means(img)
    out, gains = enhance(img)
    after = channel_means(out)

    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.all(gains > 0)
    spread_before = before.max() - before.min()
    spread_after = after.max() - after.min()
    assert spread_after < spread_before * 0.05, (spread_before, spread_after)

    print("self-test OK")
    print(f"  rata-rata kanal sebelum : {np.round(before, 4)}  (sebaran {spread_before:.4f})")
    print(f"  gain                    : {np.round(gains, 4)}")
    print(f"  rata-rata kanal sesudah : {np.round(after, 4)}  (sebaran {spread_after:.6f})")


if __name__ == "__main__":
    _self_test()
