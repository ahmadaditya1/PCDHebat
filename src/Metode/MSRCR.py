"""Multi-Scale Retinex with Color Restoration (MSRCR) untuk citra bawah air.

Implementasi manual dengan numpy saja (tanpa cv2 / skimage / scipy).
PIL hanya dipakai untuk baca-tulis berkas citra, seluruh perhitungan di numpy.

Alur algoritma (Jobson et al., 1997):
1. Skala citra ke 0-255, lalu tambahkan offset eps di domain log (mencegah log(0)).
2. Single-Scale Retinex (SSR) per kanal: log(I+eps) - log(G_sigma * I + eps).
3. Multi-Scale Retinex (MSR): rata-rata terbobot SSR pada beberapa skala sigma.
4. Color Restoration (CR): beta * log(alpha * I_c / sum_j I_j) menekan kanal yang
   energinya kecil supaya hasil tidak pudar/abu-abu.
5. MSRCR = CR * MSR, lalu normalisasi gain-offset: G * MSRCR + b.
6. Simplest color balance: potong p% ekor teratas & terbawah tiap kanal, regang ke [0, 1].

Konvolusi Gaussian dikerjakan di domain frekuensi (FFT separable 1D per baris dan
per kolom) supaya tetap cepat untuk sigma besar (sampai 250 piksel). Hasilnya sama
dengan konvolusi langsung sampai galat mesin (~1e-16), lihat `_self_test()`.

Pemakaian:
    from MSRCR import enhance, enhance_file
    out, info = enhance(img)                  # img float [0,1], shape (H, W, 3)
    enhance_file("in.png", "out.png")         # baca -> proses -> simpan

Uji mandiri:
    python src/Metode/MSRCR.py
"""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1.0  # offset pada skala 0-255 agar log(0) tidak terjadi
DEFAULT_SIGMAS = (15.0, 80.0, 250.0)


def load(path) -> np.ndarray:
    """Baca citra sebagai float64 RGB pada rentang [0, 1]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return arr


def save(path, img: np.ndarray) -> None:
    """Simpan citra float [0, 1] sebagai PNG 8-bit."""
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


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

    Menerima citra 2D (H, W) atau 3D (H, W, C); kanal diproses sekaligus.
    Kernel dipotong pada 3 sigma (99,7% massa) dan dinormalisasi.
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

    # Konvolusi 1D sepanjang baris: padding r di kiri-kanan, ambil hasil di [2r, 2r+w)
    pad = np.pad(a, ((0, 0), (r, r), (0, 0)), mode="reflect")
    n = _next_fast_len(pad.shape[1] + 2 * r)
    spec = np.fft.rfft(pad, n=n, axis=1) * np.fft.rfft(kernel, n=n)[:, None]
    rows = np.fft.irfft(spec, n=n, axis=1)[:, 2 * r:2 * r + w]

    # Konvolusi 1D sepanjang kolom
    pad = np.pad(rows, ((r, r), (0, 0), (0, 0)), mode="reflect")
    n = _next_fast_len(pad.shape[0] + 2 * r)
    spec = np.fft.rfft(pad, n=n, axis=0) * np.fft.rfft(kernel, n=n)[:, None, None]
    out = np.fft.irfft(spec, n=n, axis=0)[2 * r:2 * r + h]

    return out if is3d else out[:, :, 0]


def single_scale_retinex(channel: np.ndarray, sigma: float) -> np.ndarray:
    """SSR satu kanal (skala 0-255): log(I + eps) - log(G_sigma * I + eps)."""
    blurred = gaussian_blur(channel, sigma)
    return np.log(channel + EPS) - np.log(blurred + EPS)


def multi_scale_retinex(
    img255: np.ndarray,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    weights: tuple[float, ...] | None = None,
) -> np.ndarray:
    """MSR: jumlah terbobot SSR beberapa skala, untuk seluruh kanal sekaligus."""
    if weights is None:
        weights = tuple(1.0 / len(sigmas) for _ in sigmas)
    if len(weights) != len(sigmas):
        raise ValueError(f"jumlah bobot ({len(weights)}) != jumlah sigma ({len(sigmas)})")

    log_img = np.log(img255 + EPS)
    msr = np.zeros_like(img255)
    for w, s in zip(weights, sigmas):
        msr += w * (log_img - np.log(gaussian_blur(img255, s) + EPS))
    return msr


def color_restoration(
    img255: np.ndarray,
    alpha: float = 125.0,
    beta: float = 46.0,
) -> np.ndarray:
    """Color Restoration Factor C_c = beta * log(alpha * I_c / sum_j I_j)."""
    total = img255.sum(axis=-1, keepdims=True) + 3.0 * EPS
    return beta * np.log(alpha * (img255 + EPS) / total)


def simplest_color_balance(
    img: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 1.0,
) -> np.ndarray:
    """Potong ekor persentil tiap kanal lalu regang linear ke [0, 1]."""
    out = np.zeros_like(img)
    for c in range(img.shape[-1]):
        ch = img[..., c]
        lo = np.percentile(ch, low_pct)
        hi = np.percentile(ch, 100.0 - high_pct)
        if hi - lo < 1e-6:
            # kanal nyaris konstan: tidak ada rentang yang bisa diregangkan
            out[..., c] = 0.5
        else:
            out[..., c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
    return out


def enhance(
    img: np.ndarray,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    weights: tuple[float, ...] | None = None,
    alpha: float = 125.0,
    beta: float = 46.0,
    gain: float = 192.0,
    offset: float = -30.0,
    low_pct: float = 1.0,
    high_pct: float = 1.0,
) -> tuple[np.ndarray, dict]:
    """Terapkan MSRCR.

    Parameter
    ---------
    img : np.ndarray
        Citra float pada rentang [0, 1], shape (H, W, 3).
    sigmas : tuple[float, ...]
        Skala Gaussian, default (15, 80, 250).
    weights : tuple[float, ...] | None
        Bobot tiap skala, default merata 1/N.
    alpha, beta : float
        Parameter color restoration, default 125 dan 46.
    gain, offset : float
        Normalisasi gain-offset setelah MSRCR, default 192 dan -30.
    low_pct, high_pct : float
        Persentase ekor yang dipotong di simplest color balance, default 1% / 1%.

    Return
    ------
    (out, info)
        out  : citra hasil, float64 [0, 1], shape sama seperti input
        info : dict statistik (mean_before, mean_after, std_after, dan parameter)
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")

    img255 = img * 255.0

    msr = multi_scale_retinex(img255, sigmas, weights)
    cr = color_restoration(img255, alpha, beta)
    msrcr = gain * (cr * msr) + offset
    out = simplest_color_balance(msrcr, low_pct, high_pct)

    info = {
        "sigmas": tuple(float(s) for s in sigmas),
        "mean_before": float(img.mean()),
        "mean_after": float(out.mean()),
        "std_after": float(out.std()),
    }
    return out, info


def enhance_file(
    src,
    dst,
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    **kwargs,
) -> tuple[np.ndarray, dict]:
    """Baca `src`, terapkan MSRCR, simpan ke `dst`. Mengembalikan (out, info)."""
    out, info = enhance(load(src), sigmas=sigmas, **kwargs)
    save(dst, out)
    return out, info


def _self_test() -> None:
    """Uji sifat dasar: konvolusi benar, kontras naik, rentang tetap [0, 1]."""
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
    err = float(np.abs(direct - gaussian_blur(probe, sigma)).max())
    assert err < 1e-9, err

    # 2. Citra kebiruan sintetis: kontras naik, rentang terjaga
    rng = np.random.default_rng(0)
    base = rng.uniform(0.05, 0.55, size=(96, 96))
    img = np.clip(np.stack([base * 0.45, base * 0.95, base * 1.3], axis=-1), 0, 1)
    std_before = float(img.std())
    out, info = enhance(img)

    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    std_after = float(out.std())
    assert std_after > std_before, (std_before, std_after)

    # 3. Citra konstan: MSR = 0 sehingga hasilnya seragam (tidak meledak)
    flat, _ = enhance(np.full((32, 32, 3), 0.8))
    assert float(flat.std()) < 1e-6, float(flat.std())

    print("self-test OK")
    print(f"  galat konvolusi FFT vs langsung : {err:.2e}")
    print(f"  rata-rata sebelum -> sesudah    : {info['mean_before']:.4f} -> {info['mean_after']:.4f}")
    print(f"  std kontras sebelum -> sesudah  : {std_before:.4f} -> {std_after:.4f}")


if __name__ == "__main__":
    _self_test()
