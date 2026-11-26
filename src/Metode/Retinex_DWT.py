"""Hibrida Multi-Scale Retinex + 2D Haar DWT untuk citra bawah air.

Tahap Retinex bekerja pada intensitas RGB rata-rata untuk meratakan iluminasi,
kemudian DWT Haar menekan detail/noise berlebih dan memperkuat struktur. Warna
direkonstruksi melalui rasio intensitas sehingga rasio kanal masukan terjaga.
Hanya NumPy dipakai untuk komputasi; PIL hanya untuk I/O.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

import DWT
from MSRCR import gaussian_blur

EPS = 1e-12
LOG_EPS = 1e-6
DEFAULT_SIGMAS = (15.0, 80.0, 250.0)
DEFAULT_GAIN = 1.4
DEFAULT_CLIP = 1.0
V_FLOOR = 1e-3
RATIO_MAX = 32.0
VARIANTS = ("intensity", "perchannel")


def load(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def save(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(img) * 255.0 + .5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _stretch(x: np.ndarray, clip_pct: float) -> np.ndarray:
    lo, hi = np.percentile(x, (clip_pct, 100.0 - clip_pct))
    if hi - lo < EPS:
        return x.copy()
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def msr_stage_intensity(v: np.ndarray, sigmas=DEFAULT_SIGMAS,
                        clip_pct: float = DEFAULT_CLIP) -> np.ndarray:
    """MSR pada satu intensitas [0,1], diakhiri regangan persentil."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 2:
        raise ValueError("msr_stage_intensity membutuhkan matriks 2D")
    if not sigmas or any(s <= 0 for s in sigmas):
        raise ValueError("sigmas harus berisi nilai positif")
    log_v = np.log(v + LOG_EPS)
    msr = np.zeros_like(v)
    for sigma in sigmas:
        msr += log_v - np.log(gaussian_blur(v, float(sigma)) + LOG_EPS)
    return _stretch(msr / len(sigmas), clip_pct)


def _soft_threshold(detail: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)


def dwt_stage_intensity(v: np.ndarray, gain: float = DEFAULT_GAIN,
                        clip_pct: float = DEFAULT_CLIP) -> tuple[np.ndarray, float]:
    """Denoising Donoho dan penguatan detail pada satu kanal berdimensi genap."""
    ll, (lh, hl, hh) = DWT.dwt2(v, "haar")
    sigma = float(np.median(np.abs(hh)) / .6745)
    threshold = sigma * np.sqrt(2.0 * np.log(max(hh.size, 2)))
    details = tuple(gain * _soft_threshold(d, threshold) for d in (lh, hl, hh))
    # LL Haar berskala dua kali intensitas; kembalikan ke skala tersebut.
    return DWT.idwt2((_stretch(ll, clip_pct) * 2.0, details), "haar"), threshold


def _intensity_pipeline(v: np.ndarray, sigmas, gain: float, clip_pct: float):
    h, w = v.shape
    msr = msr_stage_intensity(v, sigmas, clip_pct)
    padded = np.pad(msr, ((0, h % 2), (0, w % 2)), mode="edge")
    enhanced, threshold = dwt_stage_intensity(padded, gain, clip_pct)
    return enhanced[:h, :w], threshold, msr


def enhance(img: np.ndarray, sigmas=DEFAULT_SIGMAS, gain: float = DEFAULT_GAIN,
            clip_pct: float = DEFAULT_CLIP, variant: str = "intensity") -> tuple[np.ndarray, dict]:
    """Terapkan Retinex-DWT, mengembalikan citra [0,1] dan statistik proses."""
    x = np.asarray(img, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {x.shape}")
    if variant not in VARIANTS:
        raise ValueError(f"variant harus salah satu dari {VARIANTS}")
    if gain < 0 or not 0 <= clip_pct < 50:
        raise ValueError("gain harus >= 0 dan clip_pct pada [0, 50)")

    v = x.mean(axis=-1)
    if variant == "intensity":
        v_enh, threshold, v_msr = _intensity_pipeline(v, sigmas, gain, clip_pct)
        ratio = np.minimum(v_enh / np.maximum(v, V_FLOOR), RATIO_MAX)
        raw = x * ratio[..., None]
        ratio_max = float(ratio.max())
    else:
        channels, thresholds = [], []
        for c in range(3):
            out_c, t, _ = _intensity_pipeline(x[..., c], sigmas, gain, clip_pct)
            channels.append(out_c)
            thresholds.append(t)
        raw = np.stack(channels, axis=-1)
        v_enh, v_msr = raw.mean(axis=-1), np.full_like(v, np.nan)
        threshold, ratio_max = float(np.mean(thresholds)), float("nan")

    clip_out = float(np.mean(np.any((raw < 0) | (raw > 1), axis=-1)) * 100.0)
    out = np.clip(raw, 0.0, 1.0)
    return out, {
        "sigmas": tuple(float(s) for s in sigmas), "gain": float(gain),
        "clip_pct": float(clip_pct), "variant": variant,
        "mean_before": float(x.mean()), "mean_after": float(out.mean()),
        "std_after": float(out.std()), "v_mean_before": float(v.mean()),
        "v_msr_mean": float(v_msr.mean()) if variant == "intensity" else float("nan"),
        "v_mean_after": float(v_enh.mean()),
        "v_std_before": float(v.std()), "v_std_after": float(out.mean(axis=-1).std()),
        "threshold_mean": float(threshold), "ratio_max": ratio_max,
        "clip_pct_out": clip_out,
        "color_shift": float(np.abs(x.mean((0, 1)) - out.mean((0, 1))).max()),
    }


def enhance_file(src, dst, **kwargs):
    out, info = enhance(load(src), **kwargs)
    save(dst, out)
    return out, info


def _self_test() -> None:
    rng = np.random.default_rng(8)
    probe = rng.normal(size=(64, 66))
    err_rec = float(np.abs(probe - DWT.idwt2(DWT.dwt2(probe))).max())
    assert err_rec < 1e-12, err_rec
    # Konstan tidak boleh menghasilkan NaN atau perubahan artifisial.
    flat, _ = enhance(np.full((32, 40, 3), .8))
    assert np.isfinite(flat).all() and float(flat.std()) < 1e-6
    base = rng.uniform(.03, .7, size=(65, 67))
    img = np.stack([base * .5, base * .9, base], axis=-1)
    out, info = enhance(img)
    assert out.shape == img.shape and np.isfinite(out).all()
    assert 0 <= out.min() <= out.max() <= 1
    assert info["ratio_max"] <= RATIO_MAX + EPS
    # Di piksel tidak terklip, rasio RGB harus dilestarikan.
    free = (out > 0).all(-1) & (out < 1).all(-1) & (img.mean(-1) > V_FLOOR)
    ratio_err = float(np.abs(out[free] / out[free].mean(-1, keepdims=True)
                             - img[free] / img[free].mean(-1, keepdims=True)).max())
    assert ratio_err < 1e-9, ratio_err
    pc, _ = enhance(img, variant="perchannel")
    assert np.isfinite(pc).all() and pc.shape == img.shape
    print("self-test Retinex-DWT OK")
    print(f"  galat rekonstruksi DWT: {err_rec:.2e}")
    print(f"  galat rasio warna: {ratio_err:.2e}; ratio_max: {info['ratio_max']:.2f}")


if __name__ == "__main__":
    _self_test()
