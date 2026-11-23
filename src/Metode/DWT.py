"""Discrete Wavelet Transform (Haar) untuk peningkatan citra bawah air.

Implementasi ini sengaja hanya memakai NumPy untuk operasi piksel dan PIL untuk
I/O.  Haar dipakai sebagai default karena basisnya ortogonal, cepat, dan memberi
perfect reconstruction hingga galat floating-point.  Nama ``db2`` diterima
sebagai alias yang ditolak secara eksplisit: db2 belum diimplementasikan agar
tidak memberi kesan keliru bahwa transformasi non-Haar sudah tervalidasi.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

EPS = 1e-12


def load(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def save(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(np.asarray(img) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(a, mode="RGB").save(path)


def _check_wavelet(wavelet: str) -> None:
    if wavelet.lower() != "haar":
        raise ValueError("hanya wavelet 'haar' yang telah divalidasi (db2 belum tersedia)")


def dwt2(channel: np.ndarray, wavelet: str = "haar") -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """DWT Haar 2D satu level untuk kanal berdimensi genap.

    Urutan detail adalah (LH, HL, HH): perubahan arah-y, arah-x, dan diagonal.
    ``enhance`` menangani dimensi ganjil sebelum memanggil fungsi ini.
    """
    _check_wavelet(wavelet)
    x = np.asarray(channel, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] % 2 or x.shape[1] % 2:
        raise ValueError("dwt2 Haar membutuhkan kanal 2D dengan tinggi dan lebar genap")
    a, b = x[0::2, 0::2], x[0::2, 1::2]
    c, d = x[1::2, 0::2], x[1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (a + b - c - d) * 0.5
    hl = (a - b + c - d) * 0.5
    hh = (a - b - c + d) * 0.5
    return ll, (lh, hl, hh)


def idwt2(coeffs: tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]], wavelet: str = "haar") -> np.ndarray:
    """Inverse dari :func:`dwt2` Haar satu level."""
    _check_wavelet(wavelet)
    ll, (lh, hl, hh) = coeffs
    ll, lh, hl, hh = (np.asarray(v, dtype=np.float64) for v in (ll, lh, hl, hh))
    if not (ll.shape == lh.shape == hl.shape == hh.shape and ll.ndim == 2):
        raise ValueError("seluruh sub-band harus matriks 2D dengan bentuk sama")
    out = np.empty((ll.shape[0] * 2, ll.shape[1] * 2), dtype=np.float64)
    out[0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    out[0::2, 1::2] = (ll + lh - hl - hh) * 0.5
    out[1::2, 0::2] = (ll - lh + hl - hh) * 0.5
    out[1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return out


def _stretch_ll(ll: np.ndarray, clip_pct: float) -> np.ndarray:
    lo, hi = np.percentile(ll, (clip_pct, 100.0 - clip_pct))
    if hi - lo < EPS:
        return ll.copy()
    # LL Haar berada pada skala dua kali intensitas asli; kembalikan ke skala itu.
    return np.clip((ll - lo) / (hi - lo), 0.0, 1.0) * 2.0


def _soft_threshold(detail: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)


def enhance(img: np.ndarray, wavelet: str = "haar", level: int = 1,
            gain: float = 1.4, clip_pct: float = 1.0) -> tuple[np.ndarray, dict]:
    """Naikkan kontras LL dan denoise/boost sub-band detail DWT.

    Saat ini level=1 adalah desain yang tervalidasi; parameter dipertahankan di
    API/CLI supaya perluasan multi-level dapat dilakukan tanpa mematahkan runner.
    """
    _check_wavelet(wavelet)
    if level != 1:
        raise ValueError("saat ini hanya level=1 yang telah divalidasi")
    if gain < 0 or not 0 <= clip_pct < 50:
        raise ValueError("gain harus >= 0 dan clip_pct pada [0, 50)")
    x = np.asarray(img, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {x.shape}")
    h, w = x.shape[:2]
    padded = np.pad(x, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    out = np.empty_like(padded)
    thresholds = []
    for c in range(3):
        ll, (lh, hl, hh) = dwt2(padded[..., c], wavelet)
        sigma = float(np.median(np.abs(hh)) / 0.6745)
        threshold = sigma * np.sqrt(2.0 * np.log(max(hh.size, 2)))
        details = tuple(gain * _soft_threshold(d, threshold) for d in (lh, hl, hh))
        out[..., c] = idwt2((_stretch_ll(ll, clip_pct), details), wavelet)
        thresholds.append(threshold)
    out = np.clip(out[:h, :w], 0.0, 1.0)
    return out, {"mean_before": float(x.mean()), "mean_after": float(out.mean()),
                 "std_after": float(out.std()), "threshold_mean": float(np.mean(thresholds))}


def enhance_file(src: str | Path, dst: str | Path, **kwargs) -> tuple[np.ndarray, dict]:
    out, info = enhance(load(src), **kwargs)
    save(dst, out)
    return out, info


def _self_test() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 66))
    recon = idwt2(dwt2(x))
    err = float(np.max(np.abs(x - recon)))
    assert err < 1e-12, err
    img = np.clip(rng.normal(0.35, 0.06, size=(65, 67, 3)), 0, 1)
    out, info = enhance(img)
    assert out.shape == img.shape and np.isfinite(out).all()
    assert 0 <= out.min() <= out.max() <= 1
    print("self-test OK")
    print(f"  galat rekonstruksi maksimum: {err:.3e}")
    print(f"  mean sebelum -> sesudah: {info['mean_before']:.4f} -> {info['mean_after']:.4f}")


if __name__ == "__main__":
    _self_test()
