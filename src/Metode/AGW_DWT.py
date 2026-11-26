"""Hibrida AGW + 2D DWT (Haar) untuk peningkatan citra bawah air.

Implementasi manual dengan numpy saja (PIL hanya untuk baca-tulis berkas).
Kaskade dua tahap yang memisahkan dua penyebab degradasi:

1. Adaptive Gray World (AGW) - domain warna
   Kompensasi atenuasi kanal R & B berbasis kanal G, lalu penyeimbangan warna
   adaptif gabungan rata-rata global dan rata-rata lokal 21x21
   (Wong et al., IEICE Trans. Fundamentals E102-A(11), 2019, Eq. 1-6).
   Tahap ini memakai `AGW.enhance` apa adanya supaya hasilnya identik dengan
   metode AGW murni yang sudah dievaluasi.

2. 2D DWT Haar level 1 pada kanal intensitas - domain kontras/detail
   V = mean(R, G, B). Sub-band LL diregangkan persentil 1-99% (lalu dikembalikan
   ke skala intensitas, x2), detail LH/HL/HH di-soft-threshold universal
   (sigma = median|HH|/0,6745, tau = sigma*sqrt(2 ln N)) lalu dikali gain.
   Rumus sama dengan `DWT.py`.

3. Rekonstruksi berbasis rasio (pelestarian warna)
   I_out = clip(I_AGW * V_enh / V, 0, 1). Rasio spektral R/G dan B/G hasil AGW
   tidak berubah, sehingga kontras naik tanpa membatalkan koreksi warna AGW.

Varian `variant="perchannel"` disediakan hanya untuk ablasi: tahap DWT langsung
dikenakan pada tiap kanal RGB (seperti `DWT.enhance`), yang meregangkan kanal
secara terpisah sehingga cenderung menggeser warna.

Pemakaian:
    from AGW_DWT import enhance, enhance_file
    out, info = enhance(img)                       # varian intensitas (utama)
    out, info = enhance(img, variant="perchannel") # ablasi

Uji mandiri:
    python src/Metode/AGW_DWT.py
"""
from __future__ import annotations

import numpy as np
from PIL import Image

import AGW
import DWT

EPS = 1e-12
DEFAULT_LAMBDA = 0.75
DEFAULT_L = 10
DEFAULT_GAMMA = 1.0
DEFAULT_GAIN = 1.4
DEFAULT_CLIP = 1.0
# Batas bawah intensitas dan rasio. Tanpa ini, piksel yang intensitasnya mendekati
# nol membuat rasio V_enh/V meledak (terukur sampai 3,4e11 pada 50 citra) dan
# piksel tersebut menjadi titik putih setelah clipping.
V_FLOOR = 1e-3
RATIO_MAX = 32.0
VARIANTS = ("intensity", "perchannel")


def load(path) -> np.ndarray:
    """Baca citra sebagai float64 RGB pada rentang [0, 1]."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def save(path, img: np.ndarray) -> None:
    """Simpan citra float [0, 1] sebagai PNG 8-bit."""
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


# --------------------------------------------------------------------------
# Primitif DWT (memakai transform dari DWT.py, rumus sub-band ditulis di sini)
# --------------------------------------------------------------------------
def _stretch_ll(ll: np.ndarray, clip_pct: float) -> np.ndarray:
    """Regang LL ke persentil clip_pct..100-clip_pct, kembalikan ke skala intensitas."""
    lo, hi = np.percentile(ll, (clip_pct, 100.0 - clip_pct))
    if hi - lo < EPS:
        return ll.copy()
    return np.clip((ll - lo) / (hi - lo), 0.0, 1.0) * 2.0


def _soft_threshold(detail: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0)


def dwt_stage_intensity(v: np.ndarray, gain: float = DEFAULT_GAIN,
                        clip_pct: float = DEFAULT_CLIP) -> tuple[np.ndarray, float]:
    """Tahap DWT pada satu kanal intensitas. Mengembalikan (v_enh, threshold)."""
    ll, (lh, hl, hh) = DWT.dwt2(v, "haar")
    sigma = float(np.median(np.abs(hh)) / 0.6745)
    threshold = sigma * np.sqrt(2.0 * np.log(max(hh.size, 2)))
    details = tuple(gain * _soft_threshold(d, threshold) for d in (lh, hl, hh))
    return DWT.idwt2((_stretch_ll(ll, clip_pct), details), "haar"), threshold


# --------------------------------------------------------------------------
# Hibrida
# --------------------------------------------------------------------------
def enhance(img: np.ndarray, lam: float = DEFAULT_LAMBDA, L: int = DEFAULT_L,
            gamma: float = DEFAULT_GAMMA, gain: float = DEFAULT_GAIN,
            clip_pct: float = DEFAULT_CLIP,
            variant: str = "intensity") -> tuple[np.ndarray, dict]:
    """Terapkan hibrida AGW -> 2D DWT. Mengembalikan (out, info)."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")
    if variant not in VARIANTS:
        raise ValueError(f"variant harus salah satu dari {VARIANTS}")
    if gain < 0 or not 0 <= clip_pct < 50:
        raise ValueError("gain harus >= 0 dan clip_pct pada [0, 50)")

    # Tahap 1 - warna
    i_agw, agw_info = AGW.enhance(img, lam=lam, L=L, gamma=gamma)
    h, w = i_agw.shape[:2]

    if variant == "perchannel":
        out_raw, _ = DWT.enhance(i_agw, wavelet="haar", level=1,
                                gain=gain, clip_pct=clip_pct)
        v_before = float(i_agw.mean())
        v_after = float(out_raw.mean())
        threshold = float("nan")
        ratio_max = float("nan")
        color_shift = float(np.abs(
            i_agw.mean(axis=(0, 1)) - out_raw.mean(axis=(0, 1))).max())
    else:
        # Tahap 2 - kontras/detail pada intensitas (pad ke dimensi genap)
        v = i_agw.mean(axis=-1)
        padded = np.pad(v, ((0, h % 2), (0, w % 2)), mode="edge")
        v_enh, threshold = dwt_stage_intensity(padded, gain, clip_pct)
        v_enh = v_enh[:h, :w]
        v_before = float(v.mean())
        v_after = float(v_enh.mean())

        ratio = np.minimum(v_enh / np.maximum(v, V_FLOOR), RATIO_MAX)
        ratio_max = float(ratio.max())
        out_raw = i_agw * ratio[..., None]
        color_shift = float(np.abs(
            i_agw.mean(axis=(0, 1)) - out_raw.mean(axis=(0, 1))).max())

    clip_out = float(np.mean(np.any(out_raw > 1.0, axis=2)) * 100.0)
    out = np.clip(out_raw, 0.0, 1.0)

    info = {
        "lambda": float(lam), "L": int(L), "gamma": float(gamma),
        "gain": float(gain), "clip_pct": float(clip_pct), "variant": variant,
        "mean_before": float(img.mean()),
        "mean_after": float(out.mean()),
        "std_after": float(out.std()),
        "v_mean_before": v_before,
        "v_mean_after": v_after,
        "v_std_before": float(i_agw.mean(axis=-1).std()),
        "v_std_after": float(out.mean(axis=-1).std()),
        "threshold_mean": float(threshold),
        "ratio_max": ratio_max,
        "clip_pct_out": clip_out,
        "color_shift": color_shift,
        "agw_adaptive_m": agw_info["adaptive_m"],
        "agw_clip_pct": agw_info["clip_pct"],
    }
    return out, info


def enhance_file(src, dst, **kwargs) -> tuple[np.ndarray, dict]:
    out, info = enhance(load(src), **kwargs)
    save(dst, out)
    return out, info


# --------------------------------------------------------------------------
# Uji mandiri
# --------------------------------------------------------------------------
def _self_test() -> None:
    # 1. Rekonstruksi DWT
    rng = np.random.default_rng(0)
    probe = rng.normal(size=(64, 66))
    err_rec = float(np.abs(probe - DWT.idwt2(DWT.dwt2(probe))).max())

    # 2. Tahap DWT intensitas harus sama dengan DWT.enhance pada citra gray
    gray = np.clip(rng.normal(0.4, 0.08, size=(65, 67)), 0, 1)
    v_pad = np.pad(gray, ((0, gray.shape[0] % 2), (0, gray.shape[1] % 2)), mode="edge")
    mine, _ = dwt_stage_intensity(v_pad, DEFAULT_GAIN, DEFAULT_CLIP)
    mine = mine[:gray.shape[0], :gray.shape[1]]
    theirs, _ = DWT.enhance(np.repeat(gray[..., None], 3, axis=-1))
    err_dwt = float(np.abs(mine - theirs.mean(axis=-1)).max())

    # 3. Pelestarian rasio warna
    base = rng.uniform(0.05, 0.85, size=(96, 128))
    img = np.clip(np.stack([base * 0.55, base * 0.95, base * 1.1], axis=-1), 0, 1)
    out, info = enhance(img)
    i_agw, _ = AGW.enhance(img)
    v = i_agw.mean(axis=-1)
    v_out = out.mean(axis=-1)
    free = (out < 1.0).all(axis=-1) & (out > 0.0).all(axis=-1) & (v > 1e-3)
    ratio_err = float(np.abs(out[free] / np.maximum(v_out[free, None], EPS)
                             - i_agw[free] / np.maximum(v[free, None], EPS)).max())

    # 4. Sifat keluaran
    assert out.shape == img.shape and np.isfinite(out).all()
    assert 0.0 <= out.min() and out.max() <= 1.0

    # 5. Citra seragam tidak boleh crash / menghasilkan NaN
    flat, _ = enhance(np.full((32, 40, 3), 0.8))
    assert np.isfinite(flat).all() and float(flat.std()) < 1e-6

    # 6. Varian ablasi juga harus valid
    out_pc, _ = enhance(img, variant="perchannel")
    assert out_pc.shape == img.shape and np.isfinite(out_pc).all()

    print("self-test AGW-DWT")
    print(f"  galat rekonstruksi DWT          : {err_rec:.2e}  (harus < 1e-12)")
    print(f"  galat tahap DWT vs DWT.enhance  : {err_dwt:.2e}  (harus < 1e-9)")
    print(f"  galat pelestarian rasio warna   : {ratio_err:.2e}  (harus < 1e-9)")
    print(f"  intensitas std {info['v_std_before']:.4f} -> {info['v_std_after']:.4f}, "
          f"threshold {info['threshold_mean']:.4f}, ratio_max {info['ratio_max']:.2f}, "
          f"clip {info['clip_pct_out']:.2f}%")
    assert info["ratio_max"] <= RATIO_MAX + 1e-9, info["ratio_max"]
    print("  OK")
    assert err_rec < 1e-12 and err_dwt < 1e-9 and ratio_err < 1e-9


if __name__ == "__main__":
    _self_test()
