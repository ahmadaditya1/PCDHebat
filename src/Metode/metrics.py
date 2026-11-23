"""Sembilan metrik evaluasi citra bawah air, implementasi manual dengan numpy.

Tidak memakai library image processing (tanpa cv2 / skimage / scipy).
Yang dipakai hanya numpy untuk operasi matriks; math dipakai untuk gamma/atenuasi.

Metrik:
  Full-reference (dibandingkan dengan citra reference bersih)
    - MSE    mean squared error
    - PSNR   peak signal-to-noise ratio
    - SSIM   structural similarity (Wang et al. 2004)
    - PCQI   patch-based contrast quality index (Wang et al. 2015)
  No-reference (dinilai pada citra hasil enhancement saja)
    - UIQM   Panetta et al. 2016
    - UCIQE  Yang & Sowmya 2015
    - AG     average gradient
    - IE     image entropy
    - NIQE   Mittal et al. 2013 (parameter resmi dari niqe_modelparameters.mat)

Skala kerja:
  - Citra masuk sebagai float [0, 1] shape (H, W, 3), hasil konversi dari uint8.
  - Metrik yang secara konvensi bekerja pada 0-255 (MSE, PSNR, SSIM, PCQI, UIQM)
    dikalikan 255 di dalam fungsinya, jadi pemanggil tidak perlu mengurus skala.
  - AG memakai skala [0, 1] agar konsisten dengan tahap labeling
    (`src/labeling/features.py`, Xue 2024 Eq. 36).

Catatan implementasi penting (dibahas di paper):
  - UISM memakai bobot kanal 0.299 / 0.587 / 0.114 sesuai paper Panetta 2016.
    Banyak implementasi publik menulis 0.144 untuk kanal biru (salah ketik yang
    menyebar); di sini dipakai nilai paper.
  - NIQE memakai kanal Y BT.601 rentang 16-235 seperti implementasi rujukan
    (BasicSR / IQA-PyTorch), bukan grayscale sederhana.
  - PCQI mengikuti kode MATLAB penulis (window Gaussian 11x11 sigma 1.5, C = 3,
    L = 256), bukan patch 8x8 non-overlap.

Pemakaian:
    from metrics import evaluate_pair
    skor = evaluate_pair(ref_img, out_img)     # keduanya float [0,1] (H,W,3)
"""
from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------------------
# Konstanta
# --------------------------------------------------------------------------
EPS = 1e-12
L_255 = 255.0

UIQM_C1, UIQM_C2, UIQM_C3 = 0.0282, 0.2953, 3.5753   # Panetta 2016
UCIQE_C1, UCIQE_C2, UCIQE_C3 = 0.4680, 0.2745, 0.2576  # Yang & Sowmya 2015
PCQI_C, PCQI_L = 3.0, 256.0

NIQE_BLOCK = 96
NIQE_SIGMA = 7.0 / 6.0

_XYZ_M = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_WHITE_D65 = np.array([0.95047, 1.00000, 1.08883])
_KAPPA = 24389.0 / 27.0
_EPS_LAB = 216.0 / 24389.0

_FEATURES_FR = ("mse", "psnr", "ssim", "pcqi")
_FEATURES_NR = ("uiqm", "uciqe", "ag", "ie", "niqe")


# --------------------------------------------------------------------------
# Operasi dasar (pengganti scipy.ndimage / skimage)
# --------------------------------------------------------------------------
def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Kernel Gaussian 1D ternormalisasi, panjang `size` (ganjil)."""
    r = size // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def _conv1d(a: np.ndarray, k: np.ndarray, axis: int, mode: str = "same") -> np.ndarray:
    """Konvolusi 1D sepanjang `axis` (korelasi, seperti filter2/filter ndimage)."""
    n, L = a.shape[axis], len(k)
    r = L // 2
    if mode == "same":
        pad = [(0, 0)] * a.ndim
        pad[axis] = (r, L - 1 - r)
        src = np.pad(a, pad, mode="reflect")
        out_shape = a.shape
    elif mode == "valid":
        src = a
        out_shape = list(a.shape)
        out_shape[axis] = n - L + 1
    else:
        raise ValueError(mode)

    out = np.zeros(out_shape, dtype=np.float64)
    for i, w in enumerate(k):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(i, i + out_shape[axis])
        out += w * src[tuple(sl)]
    return out


def gaussian_blur(a: np.ndarray, sigma: float, size: int | None = None,
                  mode: str = "same") -> np.ndarray:
    """Blur Gaussian 2D separable. `a` boleh 2D atau 3D (kanal terakhir)."""
    if size is None:
        size = int(2 * round(3 * sigma) + 1)
        if size % 2 == 0:
            size += 1
    k = gaussian_kernel(size, sigma)
    out = _conv1d(np.asarray(a, dtype=np.float64), k, axis=0, mode=mode)
    out = _conv1d(out, k, axis=1, mode=mode)
    return out


def gaussian_filter2(a: np.ndarray, size: int, sigma: float) -> np.ndarray:
    """Alias agar nama mirip scipy.ndimage.gaussian_filter."""
    return gaussian_blur(a, sigma, size=size, mode="same")


def sobel_magnitude(a: np.ndarray) -> np.ndarray:
    """Sobel 3x3 (seperti ndimage.sobel pada axis 0 dan 1), lalu hypot."""
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    ky = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]])
    dx = _conv2d_kernel(a, kx)
    dy = _conv2d_kernel(a, ky)
    return np.hypot(dx, dy)


def _conv2d_kernel(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Konvolusi 2D umum (kernel kecil), padding reflect, output sama ukuran."""
    kh, kw = kernel.shape
    r_h, r_w = kh // 2, kw // 2
    src = np.pad(a, ((r_h, kh - 1 - r_h), (r_w, kw - 1 - r_w)), mode="reflect")
    h, w = a.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * src[i:i + h, j:j + w]
    return out


# --------------------------------------------------------------------------
# Konversi ruang warna manual
# --------------------------------------------------------------------------
def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luminance BT.601 pada rentang yang sama dengan input (0..1)."""
    return rgb @ np.array([0.299, 0.587, 0.114])


def to_y_bt601_255(rgb01: np.ndarray) -> np.ndarray:
    """Kanal Y rentang 16-235 (rumus rgb2ycbcr), dipakai NIQE."""
    rgb = rgb01 * 255.0
    return 16.0 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255.0


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [0,1] -> CIELab (D65), L 0-100, a/b seperti skimage."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    # Hindari ``(H,W,3) @ (3,3)``: pada NumPy 2.3/Python 3.13 build lokal,
    # operasi matmul ini sesekali mengalami segfault pada citra beresolusi
    # tertentu. Bentuk eksplisit ekuivalen, lebih mudah diaudit, dan stabil.
    xyz = np.empty_like(lin)
    xyz[..., 0] = lin[..., 0] * _XYZ_M[0, 0] + lin[..., 1] * _XYZ_M[0, 1] + lin[..., 2] * _XYZ_M[0, 2]
    xyz[..., 1] = lin[..., 0] * _XYZ_M[1, 0] + lin[..., 1] * _XYZ_M[1, 1] + lin[..., 2] * _XYZ_M[1, 2]
    xyz[..., 2] = lin[..., 0] * _XYZ_M[2, 0] + lin[..., 1] * _XYZ_M[2, 1] + lin[..., 2] * _XYZ_M[2, 2]
    xyz = xyz / _WHITE_D65

    f = np.where(xyz > _EPS_LAB, np.cbrt(xyz), (_KAPPA * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


# --------------------------------------------------------------------------
# Full-reference
# --------------------------------------------------------------------------
def mse(ref: np.ndarray, dist: np.ndarray) -> float:
    """MSE pada skala 0-255."""
    a = np.asarray(ref, dtype=np.float64) * L_255
    b = np.asarray(dist, dtype=np.float64) * L_255
    return float(np.mean((a - b) ** 2))


def psnr(ref: np.ndarray, dist: np.ndarray) -> float:
    m = mse(ref, dist)
    return float("inf") if m <= EPS else float(10.0 * math.log10(L_255 ** 2 / m))


def _ssim_gray(x: np.ndarray, y: np.ndarray) -> float:
    """SSIM untuk dua bidang 2D (sudah dalam skala 0-255)."""
    mu_x = _gauss_valid(x)
    mu_y = _gauss_valid(y)
    mu_x_sq, mu_y_sq, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y

    sigma_x_sq = _gauss_valid(x * x) - mu_x_sq
    sigma_y_sq = _gauss_valid(y * y) - mu_y_sq
    sigma_xy = _gauss_valid(x * y) - mu_xy

    c1 = (0.01 * L_255) ** 2
    c2 = (0.03 * L_255) ** 2
    num = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return float(np.mean(num / den))


def ssim(ref: np.ndarray, dist: np.ndarray) -> float:
    """SSIM Wang 2004 pada luminance: Gaussian 11x11 sigma 1.5, 'valid', 0-255."""
    x = to_gray(np.asarray(ref, dtype=np.float64)) * L_255
    y = to_gray(np.asarray(dist, dtype=np.float64)) * L_255
    return _ssim_gray(x, y)


def ssim_rgb(ref: np.ndarray, dist: np.ndarray) -> float:
    """SSIM rata-rata per kanal R, G, B (konvensi skimage `channel_axis`).

    Dilaporkan berdampingan dengan SSIM luminance karena banyak paper dan skrip
    evaluasi memakai rata-rata per kanal; selisih keduanya besar pada citra yang
    warna kanalnya berubah banyak (mis. setelah koreksi cast).
    """
    a = np.asarray(ref, dtype=np.float64) * L_255
    b = np.asarray(dist, dtype=np.float64) * L_255
    return float(np.mean([_ssim_gray(a[..., c], b[..., c]) for c in range(3)]))


def _conv2d_valid(a: np.ndarray, win: np.ndarray) -> np.ndarray:
    """Konvolusi 2D 'valid' dengan kernel penuh (dipakai SSIM/PCQI)."""
    kh, kw = win.shape
    h, w = a.shape
    out = np.zeros((h - kh + 1, w - kw + 1), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += win[i, j] * a[i:i + h - kh + 1, j:j + w - kw + 1]
    return out


def _gauss_valid(a: np.ndarray, size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Filter Gaussian 'valid' secara separable (identik dengan kernel 2D ternormalisasi).

    Gaussian 2D = hasil kali luar dua Gaussian 1D, jadi cukup dua konvolusi 1D
    dengan kernel ternormalisasi. Jauh lebih cepat daripada loop 121 tap.
    """
    k = gaussian_kernel(size, sigma)
    out = _conv1d(np.asarray(a, dtype=np.float64), k, axis=0, mode="valid")
    out = _conv1d(out, k, axis=1, mode="valid")
    return out


def pcqi(ref: np.ndarray, dist: np.ndarray) -> float:
    """PCQI mengikuti kode MATLAB penulis (Wang et al. 2015)."""
    x = to_gray(np.asarray(ref, dtype=np.float64)) * L_255
    y = to_gray(np.asarray(dist, dtype=np.float64)) * L_255

    mu1 = _gauss_valid(x)
    mu2 = _gauss_valid(y)
    sigma1_sq = np.maximum(_gauss_valid(x * x) - mu1 ** 2, 0.0)
    sigma2_sq = np.maximum(_gauss_valid(y * y) - mu2 ** 2, 0.0)
    sigma12 = _gauss_valid(x * y) - mu1 * mu2

    q_c = (4.0 / math.pi) * np.arctan((sigma12 + PCQI_C) / (sigma1_sq + PCQI_C))
    q_s = (sigma12 + PCQI_C) / (np.sqrt(sigma1_sq) * np.sqrt(sigma2_sq) + PCQI_C)
    q_i = np.exp(-np.abs(mu1 - mu2) / PCQI_L)
    return float(np.mean(q_c * q_s * q_i))


# --------------------------------------------------------------------------
# No-reference
# --------------------------------------------------------------------------
def average_gradient(gray01: np.ndarray) -> float:
    """AG skala [0,1], rumus sama dengan src/labeling/features.py (Xue 2024 Eq. 36)."""
    f = np.asarray(gray01, dtype=np.float64)
    dx = f[:-1, :-1] - f[1:, :-1]
    dy = f[:-1, :-1] - f[:-1, 1:]
    return float(np.mean(np.sqrt((dx ** 2 + dy ** 2) / 2.0)))


def entropy(gray01: np.ndarray) -> float:
    """Entropi Shannon 256 bin dari grayscale."""
    hist, _ = np.histogram(np.asarray(gray01, dtype=np.float64), bins=256, range=(0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _alpha_trimmed_mean(x: np.ndarray, alpha: float = 0.1) -> float:
    """Rata-rata asimetris terpangkas (mu_alpha pada UIQM)."""
    xs = np.sort(np.asarray(x).ravel())
    K = xs.size
    t_l, t_r = int(math.ceil(alpha * K)), int(math.floor(alpha * K))
    return float(xs[t_l + 1: K - t_r].sum() / (K - t_l - t_r))


def _block_extremes(a: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """max & min per blok w x w (vektor, tanpa loop Python)."""
    h, k2 = a.shape[0] // w, a.shape[0] // w
    k1 = a.shape[1] // w
    b = a[: k2 * w, : k1 * w]
    if b.ndim == 2:
        r = b.reshape(k2, w, k1, w)
        return r.max(axis=(1, 3)), r.min(axis=(1, 3))
    r = b.reshape(k2, w, k1, w, b.shape[2])
    return r.max(axis=(1, 3, 4)), r.min(axis=(1, 3, 4))


def _uicm(rgb255: np.ndarray) -> float:
    R, G, B = rgb255[..., 0], rgb255[..., 1], rgb255[..., 2]
    rg = (R - G).ravel()
    yb = ((R + G) / 2.0 - B).ravel()
    mu_rg, mu_yb = _alpha_trimmed_mean(rg), _alpha_trimmed_mean(yb)
    s_rg = float(np.mean((rg - mu_rg) ** 2))
    s_yb = float(np.mean((yb - mu_yb) ** 2))
    return (-0.0268 * math.sqrt(mu_rg ** 2 + mu_yb ** 2)
            + 0.1586 * math.sqrt(s_rg + s_yb))


def _eme(a: np.ndarray, w: int = 8) -> float:
    mx, mn = _block_extremes(np.asarray(a, dtype=np.float64), w)
    k1, k2 = a.shape[1] // w, a.shape[0] // w
    ok = (mx > 0) & (mn > 0)
    ratio = np.where(ok, mx / np.where(mn > 0, mn, 1.0), 1.0)
    return float(2.0 / (k1 * k2) * np.log(ratio[ok]).sum())


def _uism(rgb255: np.ndarray) -> float:
    out = 0.0
    for lam, c in zip((0.299, 0.587, 0.114), range(3)):
        ch = rgb255[..., c]
        mag = sobel_magnitude(ch)
        m = mag.max()
        if m > 0:
            mag = mag * (255.0 / m)
        out += lam * _eme(mag * ch, 8)
    return float(out)


def _uiconm(rgb255: np.ndarray, w: int = 8) -> float:
    mx, mn = _block_extremes(np.asarray(rgb255, dtype=np.float64), w)
    k1, k2 = rgb255.shape[1] // w, rgb255.shape[0] // w
    top, bot = mx - mn, mx + mn
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((bot != 0) & (top != 0), top / np.where(bot != 0, bot, 1.0), 0.0)
    val = np.where(ratio > 0, ratio * np.log(np.where(ratio > 0, ratio, 1.0)), 0.0)
    return float(-1.0 / (k1 * k2) * val.sum())


def uiqm(rgb: np.ndarray) -> float:
    """UIQM = c1*UICM + c2*UISM + c3*UIConM (Panetta et al. 2016)."""
    x = np.asarray(rgb, dtype=np.float64) * L_255
    return float(UIQM_C1 * _uicm(x) + UIQM_C2 * _uism(x) + UIQM_C3 * _uiconm(x))


def uciqe(rgb: np.ndarray) -> float:
    """UCIQE = c1*sigma_c + c2*con_l + c3*mu_s (Yang & Sowmya 2015)."""
    lab = rgb_to_lab(np.asarray(rgb, dtype=np.float64))
    lum = lab[..., 0] / 100.0
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2) / 100.0  # skala 0..~1.8

    sigma_c = float(chroma.std())
    flat = np.sort(lum.ravel())
    n_top = max(int(round(0.01 * flat.size)), 1)
    con_l = float(flat[-n_top:].mean() - flat[:n_top].mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        sat = np.where(lum > 0, chroma / np.where(lum > 0, lum, 1.0), 0.0)
    mu_s = float(sat.mean())
    return float(UCIQE_C1 * sigma_c + UCIQE_C2 * con_l + UCIQE_C3 * mu_s)


# --------------------------------------------------------------------------
# NIQE
# --------------------------------------------------------------------------
def _gammaln_vec(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.lgamma, otypes=[float])(x)


_GAM = np.arange(0.2, 10.0001, 0.001)
_GAM_REC = 1.0 / _GAM
# r_gam = Gamma(2/a)^2 / (Gamma(1/a) * Gamma(3/a)), persis seperti rujukan
_R_GAM = np.exp(2 * _gammaln_vec(2 * _GAM_REC) - _gammaln_vec(_GAM_REC) - _gammaln_vec(3 * _GAM_REC))


def _aggd_params(block: np.ndarray) -> tuple[float, float, float]:
    """Estimasi parameter AGGD berbasis momen (BRISQUE / NIQE)."""
    b = np.asarray(block, dtype=np.float64).ravel()
    left = np.sqrt(np.mean(b[b < 0] ** 2)) if np.any(b < 0) else 0.0
    right = np.sqrt(np.mean(b[b > 0] ** 2)) if np.any(b > 0) else 0.0
    if right <= 0 or left <= 0:
        return 1.0, 0.0, 0.0
    gammahat = left / right
    rhat = (np.mean(np.abs(b)) ** 2) / max(np.mean(b ** 2), EPS)
    rhatnorm = (rhat * (gammahat ** 3 + 1) * (gammahat + 1)) / ((gammahat ** 2 + 1) ** 2)
    alpha = float(_GAM[int(np.argmin((_R_GAM - rhatnorm) ** 2))])
    beta_l = left * math.sqrt(math.gamma(1.0 / alpha) / math.gamma(3.0 / alpha))
    beta_r = right * math.sqrt(math.gamma(1.0 / alpha) / math.gamma(3.0 / alpha))
    return alpha, beta_l, beta_r


def _mscn_features(block: np.ndarray) -> np.ndarray:
    """18 fitur per blok: 2 + 4 x (alpha, mean, beta_l, beta_r)."""
    alpha, bl, br = _aggd_params(block)
    feat = [alpha, (bl + br) / 2.0]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        shifted = np.roll(np.roll(block, dy, axis=0), dx, axis=1)
        a2, l2, r2 = _aggd_params(block * shifted)
        mean = (r2 - l2) * math.gamma(2.0 / a2) / math.gamma(1.0 / a2)
        feat.extend([a2, mean, l2, r2])
    return np.array(feat, dtype=np.float64)


def _normalize_mscn(y255: np.ndarray) -> np.ndarray:
    """MSCN: (Y - mu) / (sigma + 1), mu & sigma lokal dari Gaussian 7x7 sigma 7/6.

    Pembagi memakai simpangan baku lokal (bukan rata-rata lokal). Ini yang membuat
    koefisien MSCN berskala satuan, sesuai statistik pristine NIQE (beta ~ 0,9).
    """
    mu = gaussian_blur(y255, NIQE_SIGMA, size=7, mode="same")
    var = np.maximum(gaussian_blur(y255 * y255, NIQE_SIGMA, size=7, mode="same") - mu * mu, 0.0)
    return (y255 - mu) / (np.sqrt(var) + 1.0)


def _block_features(img: np.ndarray, block: int) -> np.ndarray:
    h, w = img.shape
    nh, nw = h // block, w // block
    feats = []
    for i in range(nh):
        for j in range(nw):
            pat = img[i * block:(i + 1) * block, j * block:(j + 1) * block]
            feats.append(_mscn_features(pat))
    return np.asarray(feats)


def load_niqe_params(path=None) -> tuple[np.ndarray, np.ndarray]:
    """Muat mu/cov pristine NIQE dari berkas .npz di samping modul ini."""
    import os
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "niqe_params.npz")
    z = np.load(path)
    return z["mu_pris_param"], z["cov_pris_param"]


def niqe(rgb: np.ndarray, params: tuple[np.ndarray, np.ndarray] | None = None) -> float:
    """NIQE: jarak Mahalanobis fitur MSCN/AGGD ke model pristine.

    Citra dipotong lebih dulu ke kelipatan 96 sehingga kedua skala menghasilkan
    jumlah blok yang sama (48 piksel pada citra setengah ukuran). Tanpa ini,
    penggabungan fitur antar-skala bisa gagal pada resolusi tertentu.

    Catatan: nilai lebih kecil = kualitas lebih baik (kebalikan metrik lain).
    """
    mu_p, cov_p = params if params is not None else load_niqe_params()
    y = to_y_bt601_255(np.asarray(rgb, dtype=np.float64))

    nh, nw = y.shape[0] // NIQE_BLOCK, y.shape[1] // NIQE_BLOCK
    if nh < 1 or nw < 1:
        return float("nan")
    y = y[: nh * NIQE_BLOCK, : nw * NIQE_BLOCK]

    dist_all = []
    cur = y
    for scale in (1, 2):
        norm = _normalize_mscn(cur)
        dist_all.append(_block_features(norm, NIQE_BLOCK // scale))
        if scale == 1:
            cur = _downsample2(y)

    feats = np.concatenate(dist_all, axis=1)
    mu_d = np.nanmean(feats, axis=0)
    cov_d = _nancov(feats)
    inv = np.linalg.pinv((cov_p + cov_d) / 2.0)
    diff = mu_p - mu_d
    return float(np.sqrt(np.abs(diff @ inv @ diff)))


def _nancov(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        return np.zeros((x.shape[1], x.shape[1]))
    xc = x - np.nanmean(x, axis=0)
    xc = np.nan_to_num(xc)
    return (xc.T @ xc) / (n - 1)


def _downsample2(a: np.ndarray) -> np.ndarray:
    """Downsample 0.5x dengan low-pass 3x3 lalu ambil tiap piksel kedua."""
    sm = gaussian_blur(a, 0.5, size=3, mode="same")
    return sm[::2, ::2]


# --------------------------------------------------------------------------
# Gabungan
# --------------------------------------------------------------------------
def evaluate_pair(ref: np.ndarray, out: np.ndarray,
                  niqe_model: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """Hitung 4 metrik FR (ref vs out) dan 5 metrik NR (pada out)."""
    ref = np.asarray(ref, dtype=np.float64)
    out = np.asarray(out, dtype=np.float64)
    gray = to_gray(out)
    return {
        "mse": mse(ref, out),
        "psnr": psnr(ref, out),
        "ssim": ssim(ref, out),
        "ssim_rgb": ssim_rgb(ref, out),
        "pcqi": pcqi(ref, out),
        "uiqm": uiqm(out),
        "uciqe": uciqe(out),
        "ag": average_gradient(gray),
        "ie": entropy(gray),
        "niqe": niqe(out, niqe_model),
    }


# --------------------------------------------------------------------------
# Uji mandiri
# --------------------------------------------------------------------------
def _self_test() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.05, 0.9, size=(128, 128))
    img = np.clip(np.stack([base * 0.6, base * 0.9, base * 1.1], axis=-1), 0, 1)

    print("== identitas (out == ref) ==")
    print(f"  MSE   {mse(img, img):.6f}   (harus 0)")
    print(f"  PSNR  {psnr(img, img)}   (harus inf)")
    print(f"  SSIM  {ssim(img, img):.6f}   (harus 1)")
    print(f"  PCQI  {pcqi(img, img):.6f}   (harus mendekati 1)")

    blurred = gaussian_blur(img, 2.0)
    print("\n== ref vs versi blur ==")
    print(f"  SSIM  {ssim(img, blurred):.4f}   (harus < 1)")
    print(f"  PCQI  {pcqi(img, blurred):.4f}   (harus < 1)")
    print(f"  PSNR  {psnr(img, blurred):.2f} dB")

    print("\n== rentang metrik NR pada citra uji ==")
    g = to_gray(img)
    print(f"  AG    {average_gradient(g):.5f}")
    print(f"  IE    {entropy(g):.4f}  (maks 8)")
    print(f"  UIQM  {uiqm(img):.4f}")
    print(f"  UCIQE {uciqe(img):.4f}")
    print(f"  NIQE  {niqe(img):.4f}")

    print("\n== Lab vs nilai acuan ==")
    white = np.ones((4, 4, 3))
    gray = np.full((4, 4, 3), 0.5)
    print(f"  putih  L={rgb_to_lab(white)[0,0,0]:.2f} a={rgb_to_lab(white)[0,0,1]:.2f} b={rgb_to_lab(white)[0,0,2]:.2f}")
    print(f"  abu2   L={rgb_to_lab(gray)[0,0,0]:.2f}  (skimage: 53.59)")


if __name__ == "__main__":
    _self_test()
