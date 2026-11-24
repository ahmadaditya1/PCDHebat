"""Hibrida AGW-Retinex untuk citra bawah air.

Implementasi manual dengan numpy saja (PIL hanya untuk baca-tulis berkas).
Kaskade dua tahap yang memisahkan dua penyebab degradasi:

1. Adaptive Gray World (AGW) - domain warna
   Kompensasi atenuasi kanal R & B berbasis kanal G, lalu penyeimbangan warna
   adaptif gabungan rata-rata global dan rata-rata lokal 21x21
   (Wong et al., IEICE Trans. Fundamentals E102-A(11), 2019, Eq. 1-6).

2. Multi-Scale Retinex (MSR) pada kanal intensitas - domain iluminasi
   MSR = sum_k w_k * (log V - log(G_sigma_k * V)) untuk sigma = 15, 80, 250,
   lalu peregangan kontras persentil 1%-99%.

3. Rekonstruksi warna berbasis rasio (color ratio preservation)
   I_out = clip(I_AGW * V_enh / V, 0, 1). Rasio spektral R/G dan B/G hasil AGW
   tidak berubah, sehingga kontras naik tanpa distorsi warna.

Konvolusi Gaussian dikerjakan di domain frekuensi (FFT separable 1D, border
reflect) supaya sigma 250 tetap murah. Lihat `_self_test()` untuk bukti
kesetaraannya dengan konvolusi langsung.

Pemakaian:
    from AGW_Retinex import enhance, enhance_file
    out, info = enhance(img)                  # img float [0,1], shape (H, W, 3)
    enhance_file("in.png", "out.png")         # baca -> proses -> simpan

Uji mandiri:
    python src/Metode/AGW_Retinex.py
"""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-6
DEFAULT_L = 10
DEFAULT_LAMBDA = 0.75
DEFAULT_GAMMA = 1.0
DEFAULT_SIGMAS = (15.0, 80.0, 250.0)
DEFAULT_PCT = 1.0


def load(path) -> np.ndarray:
    """Baca citra sebagai float64 RGB pada rentang [0, 1]."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def save(path, img: np.ndarray) -> None:
    """Simpan citra float [0, 1] sebagai PNG 8-bit."""
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


# --------------------------------------------------------------------------
# Primitif spasial
# --------------------------------------------------------------------------
def _box_mean_1d(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Rata-rata bergerak panjang k sepanjang `axis`, border dicerminkan.

    Memakai cumulative sum sehingga biayanya O(n) per baris, bukan O(n*k).
    `symmetric` adalah padanan MATLAB untuk pantulan cermin termasuk piksel tepi.
    """
    r = k // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode="symmetric")

    c = np.cumsum(ap, axis=axis)
    zshape = list(c.shape)
    zshape[axis] = 1
    c = np.concatenate([np.zeros(zshape, dtype=c.dtype), c], axis=axis)

    n = a.shape[axis]
    idx = np.arange(n)
    return (np.take(c, idx + k, axis=axis) - np.take(c, idx, axis=axis)) / float(k)


def local_mean(a: np.ndarray, L: int = DEFAULT_L) -> np.ndarray:
    """Rata-rata lokal pada window (2L+1) x (2L+1)."""
    k = 2 * L + 1
    return _box_mean_1d(_box_mean_1d(a, k, axis=0), k, axis=1)


def _next_fast_len(n: int) -> int:
    """Bilangan 5-smooth terkecil >= n (panjang FFT yang efisien: faktor 2, 3, 5)."""
    best = 1 << max(0, int(np.ceil(np.log2(max(n, 1)))))
    v2 = 1
    while v2 < best:
        v3 = v2
        while v3 < best:
            v5 = v3
            while v5 < n:
                v5 *= 5
            if v5 < best:
                best = v5
            v3 *= 3
        v2 *= 2
    return best


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Konvolusi Gaussian 2D separable (border reflect) lewat FFT.

    Menerima citra 2D (H, W) atau 3D (H, W, C). Kernel dipotong pada 3 sigma
    (99,7% massa) dan dinormalisasi.
    """
    if sigma <= 0:
        raise ValueError(f"sigma harus > 0, diterima {sigma}")

    r = int(np.ceil(3.0 * sigma))
    ax = np.arange(-r, r + 1, dtype=np.float64)
    kernel = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()

    is3d = img.ndim == 3
    a = img if is3d else img[:, :, None]
    h, w = a.shape[:2]

    pad = np.pad(a, ((0, 0), (r, r), (0, 0)), mode="reflect")
    n = _next_fast_len(pad.shape[1] + 2 * r)
    spec = np.fft.rfft(pad, n=n, axis=1) * np.fft.rfft(kernel, n=n)[:, None]
    rows = np.fft.irfft(spec, n=n, axis=1)[:, 2 * r:2 * r + w]

    pad = np.pad(rows, ((r, r), (0, 0), (0, 0)), mode="reflect")
    n = _next_fast_len(pad.shape[0] + 2 * r)
    spec = np.fft.rfft(pad, n=n, axis=0) * np.fft.rfft(kernel, n=n)[:, None, None]
    out = np.fft.irfft(spec, n=n, axis=0)[2 * r:2 * r + h]

    return out if is3d else out[:, :, 0]


# --------------------------------------------------------------------------
# Tahap 1: Adaptive Gray World (domain warna)
# --------------------------------------------------------------------------
def step_agw(img: np.ndarray, lam: float = DEFAULT_LAMBDA, L: int = DEFAULT_L,
             gamma: float = DEFAULT_GAMMA) -> tuple[np.ndarray, dict]:
    """AGW: kompensasi kanal R/B lalu penyeimbangan warna adaptif.

    Identik dengan `AGW.enhance` pada parameter yang sama; dipisah di sini agar
    tahap warna bisa diuji dan dipakai ulang oleh tahap Retinex.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam harus di antara 0 dan 1")

    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    m_r, m_g, m_b = float(r.mean()), float(g.mean()), float(b.mean())

    r_c = r + gamma * (m_g - m_r) * (1.0 - r) * g
    b_c = b + gamma * (m_g - m_b) * (1.0 - b) * g

    r_glob, b_glob = float(r_c.mean()), float(b_c.mean())
    if lam >= 1.0:
        r_bar = np.full_like(r_c, r_glob)
        g_bar = np.full_like(g, m_g)
        b_bar = np.full_like(b_c, b_glob)
    else:
        r_bar = lam * r_glob + (1.0 - lam) * local_mean(r_c, L)
        g_bar = lam * m_g + (1.0 - lam) * local_mean(g, L)
        b_bar = lam * b_glob + (1.0 - lam) * local_mean(b_c, L)

    m = float(((r_bar + g_bar + b_bar) / 3.0).mean())
    r_bar = np.maximum(r_bar, EPS)
    g_bar = np.maximum(g_bar, EPS)
    b_bar = np.maximum(b_bar, EPS)

    out = np.stack([r_c * m / r_bar, g * m / g_bar, b_c * m / b_bar], axis=-1)
    clip_pct = float(np.mean(np.any(out > 1.0, axis=2)) * 100.0)
    out = np.clip(out, 0.0, 1.0)

    info = {
        "lambda": float(lam),
        "L": int(L),
        "gamma": float(gamma),
        "mean_r0": m_r,
        "mean_g0": m_g,
        "mean_b0": m_b,
        "mean_r_c": r_glob,
        "mean_g_c": m_g,
        "mean_b_c": b_glob,
        "adaptive_m": m,
        "clip_pct": clip_pct,
        "out_mean": float(out.mean()),
        "out_std": float(out.std()),
    }
    return out, info


# --------------------------------------------------------------------------
# Tahap 2: Multi-Scale Retinex pada kanal intensitas
# --------------------------------------------------------------------------
def multi_scale_retinex(v: np.ndarray,
                        sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
                        weights: tuple[float, ...] | None = None) -> np.ndarray:
    """MSR intensitas: sum_k w_k * (log V - log(G_sigma_k * V))."""
    if weights is None:
        weights = tuple(1.0 / len(sigmas) for _ in sigmas)
    if len(weights) != len(sigmas):
        raise ValueError(f"jumlah bobot ({len(weights)}) != jumlah sigma ({len(sigmas)})")

    log_v = np.log(v + EPS)
    msr = np.zeros_like(v)
    for w, s in zip(weights, sigmas):
        msr += w * (log_v - np.log(gaussian_blur(v, s) + EPS))
    return msr


def step_retinex_intensity(
    v: np.ndarray,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    weights: tuple[float, ...] | None = None,
    low_pct: float = DEFAULT_PCT,
) -> tuple[np.ndarray, dict]:
    """Estimasi iluminasi bebas haze lalu regang kontras ke [0, 1].

    Bila rentang persentil menyusut (citra nyaris seragam), MSR tidak punya
    informasi yang bisa diregangkan sehingga intensitas dibiarkan apa adanya.
    """
    msr = multi_scale_retinex(v, sigmas, weights)
    lo = float(np.percentile(msr, low_pct))
    hi = float(np.percentile(msr, 100.0 - low_pct))
    if hi - lo < EPS:
        v_enh = np.clip(v, 0.0, 1.0)
        stretched = False
    else:
        v_enh = np.clip((msr - lo) / (hi - lo), 0.0, 1.0)
        stretched = True

    info = {
        "sigmas": tuple(float(s) for s in sigmas),
        "msr_p_lo": lo,
        "msr_p_hi": hi,
        "msr_stretched": stretched,
        "v_mean_before": float(v.mean()),
        "v_mean_after": float(v_enh.mean()),
        "v_std_before": float(v.std()),
        "v_std_after": float(v_enh.std()),
    }
    return v_enh, info


# --------------------------------------------------------------------------
# Tahap 3 + antarmuka utama
# --------------------------------------------------------------------------
def enhance(
    img: np.ndarray,
    lam: float = DEFAULT_LAMBDA,
    L: int = DEFAULT_L,
    gamma: float = DEFAULT_GAMMA,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    weights: tuple[float, ...] | None = None,
    low_pct: float = DEFAULT_PCT,
) -> tuple[np.ndarray, dict]:
    """Terapkan hibrida AGW-Retinex pada citra float [0, 1].

    Return
    ------
    (out, info)
        out  : citra hasil, float64 [0, 1], shape sama seperti input
        info : statistik intensitas & warna sebelum/sesudah tiap tahap
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")

    i_agw, agw_info = step_agw(img, lam=lam, L=L, gamma=gamma)

    v = i_agw.mean(axis=-1)
    v_enh, ret_info = step_retinex_intensity(v, sigmas, weights, low_pct)

    ratio = v_enh / (v + EPS)
    out = np.clip(i_agw * ratio[..., None], 0.0, 1.0)

    info = {
        "lambda": agw_info["lambda"],
        "L": agw_info["L"],
        "gamma": agw_info["gamma"],
        "sigmas": ret_info["sigmas"],
        "adaptive_m": agw_info["adaptive_m"],
        "msr_p_lo": ret_info["msr_p_lo"],
        "msr_p_hi": ret_info["msr_p_hi"],
        "ratio_max": float(ratio.max()),
        "clip_pct": float(np.mean(np.any(i_agw * ratio[..., None] > 1.0, axis=2)) * 100.0),
        "i_mean_before": float(img.mean()),
        "i_mean_after": float(out.mean()),
        "i_std_after": float(out.std()),
        "v_mean_before": ret_info["v_mean_before"],
        "v_mean_after": ret_info["v_mean_after"],
        "v_std_before": ret_info["v_std_before"],
        "v_std_after": ret_info["v_std_after"],
    }
    return out, info


def enhance_file(src, dst, **kwargs) -> tuple[np.ndarray, dict]:
    """Baca `src`, terapkan AGW-Retinex, simpan ke `dst`. Mengembalikan (out, info)."""
    out, info = enhance(load(src), **kwargs)
    save(dst, out)
    return out, info


def _self_test() -> None:
    """Uji konvolusi, kesetaraan tahap AGW, pelestarian rasio warna, dan rentang."""
    # 1. Konvolusi FFT harus sama dengan konvolusi langsung
    probe = np.random.default_rng(1).uniform(0, 1, size=(24, 30))
    sigma = 3.0
    r = int(np.ceil(3.0 * sigma))
    ax = np.arange(-r, r + 1)
    k = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    k /= k.sum()
    padded = np.pad(probe, ((r, r), (r, r)), mode="reflect")
    direct = np.zeros_like(probe)
    for i in range(2 * r + 1):
        for j in range(2 * r + 1):
            direct += k[i] * k[j] * padded[i:i + probe.shape[0], j:j + probe.shape[1]]
    conv_err = float(np.abs(direct - gaussian_blur(probe, sigma)).max())
    assert conv_err < 1e-9, conv_err

    # 2. Tahap AGW harus identik dengan metode AGW murni milik repo
    import AGW

    rng = np.random.default_rng(0)
    base = rng.uniform(0.05, 0.85, size=(96, 128))
    img = np.clip(np.stack([base * 0.5, base * 0.95, base * 1.15], axis=-1), 0, 1)
    agw_ref, _ = AGW.enhance(img, lam=DEFAULT_LAMBDA, L=DEFAULT_L, gamma=DEFAULT_GAMMA)
    agw_here, _ = step_agw(img)
    agw_err = float(np.abs(agw_ref - agw_here).max())
    assert agw_err < 1e-12, agw_err

    # 3. Rasio kanal (warna) harus terjaga: out / v_enh == AGW / v
    out, info = enhance(img)
    v = agw_here.mean(axis=-1)
    v_enh = out.mean(axis=-1)
    free = (out < 1.0).all(axis=-1) & (out > 0.0).all(axis=-1) & (v > 1e-3)
    ratio_err = float(np.abs(
        out[free] / np.maximum(v_enh[free, None], EPS)
        - agw_here[free] / np.maximum(v[free, None], EPS)
    ).max())
    assert ratio_err < 1e-9, ratio_err

    # 4. Sifat keluaran
    assert out.shape == img.shape
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0

    # 5. Citra seragam: tidak ada rentang untuk diregangkan, hasil tetap seragam
    flat, _ = enhance(np.full((32, 40, 3), 0.8))
    assert float(flat.std()) < 1e-6, float(flat.std())

    print("self-test AGW-Retinex")
    print(f"  galat konvolusi FFT vs langsung : {conv_err:.2e}")
    print(f"  galat tahap AGW vs AGW.enhance  : {agw_err:.2e}")
    print(f"  galat pelestarian rasio warna    : {ratio_err:.2e}")
    print(f"  std kontras {info['v_std_before']:.4f} -> {info['v_std_after']:.4f}, "
          f"clip {info['clip_pct']:.2f}%")
    print("  OK")


if __name__ == "__main__":
    _self_test()
