"""ARW-UIE: Metode Hibrida 3-Domain (AGW + Multi-Scale Retinex + 2D DWT + Pyramidal Fusion).

Implementasi manual dengan numpy saja (tanpa cv2 / skimage / scipy).
PIL hanya dipakai untuk baca-tulis berkas citra.

Tahapan Algoritma:
1. Adaptive Gray World (AGW): Kompensasi atenuasi kanal merah & biru berbasis kanal
   hijau, lalu penyeimbangan warna adaptif gabungan rata-rata global & lokal.
2. Multi-Scale Retinex (MSR): Perataan iluminasi multi-skala (sigma 15, 80, 250) pada
   kanal intensitas.
3. 2D Haar DWT Denoising & Sharpening: Pembersihan derau sub-band frekuensi tinggi
   (LH, HL, HH) dengan soft-thresholding Donoho serta penajaman sub-band LL.
4. Multi-Scale Pyramidal Fusion: Peleburan piramida Gaussian-Laplacian antara keluaran
   warna AGW dan citra kontras-detail hasil Retinex+DWT.

Pemakaian:
    from ARW_UIE import enhance, enhance_file
    out, info = enhance(img)                  # img float [0,1], shape (H, W, 3)
    enhance_file("in.png", "out.png")         # baca -> proses -> simpan

Uji mandiri:
    python src/Metode/ARW_UIE.py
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


# ==============================================================================
# 1. UTILITY: PERATAAN SPASIAL & BLUR GAUSSIAN (NUMPY MURNI)
# ==============================================================================

def _box_blur_2d(img_2d: np.ndarray, radius: int = 10) -> np.ndarray:
    """Perataan lokal (sliding box blur) 2D menggunakan Integral Image."""
    h, w = img_2d.shape
    padded = np.pad(img_2d, ((radius, radius), (radius, radius)), mode="reflect")
    cum = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cum = np.pad(cum, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)

    box_sum = (
        cum[2 * radius + 1 : 2 * radius + 1 + h, 2 * radius + 1 : 2 * radius + 1 + w]
        - cum[0:h, 2 * radius + 1 : 2 * radius + 1 + w]
        - cum[2 * radius + 1 : 2 * radius + 1 + h, 0:w]
        + cum[0:h, 0:w]
    )
    area = float((2 * radius + 1) ** 2)
    return box_sum / area


def _gaussian_blur_2d(img_2d: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur 2D separable (konvolusi 1D vertikal & horizontal)."""
    r = max(1, int(round(3.0 * sigma)))
    ax = np.arange(-r, r + 1, dtype=np.float64)
    kernel = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()

    h, w = img_2d.shape

    # Vertical pass (axis 0)
    padded_v = np.pad(img_2d, ((r, r), (0, 0)), mode="reflect")
    temp = np.zeros_like(img_2d, dtype=np.float64)
    for i, w_val in enumerate(kernel):
        temp += w_val * padded_v[i : i + h, :]

    # Horizontal pass (axis 1)
    padded_h = np.pad(temp, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(img_2d, dtype=np.float64)
    for j, w_val in enumerate(kernel):
        out += w_val * padded_h[:, j : j + w]
    return out


# ==============================================================================
# 2. TAHAP 1: ADAPTIVE GRAY WORLD (AGW) - DOMAIN WARNA
# ==============================================================================

def step_agw(
    rgb_float: np.ndarray,
    alpha: float = 0.75,
    alpha_rb: float = 1.0,
    radius: int = 10,
) -> np.ndarray:
    """Koreksi & penyeimbangan warna adaptif (AGW)."""
    r = rgb_float[..., 0]
    g = rgb_float[..., 1]
    b = rgb_float[..., 2]

    r_mean = float(np.mean(r))
    g_mean = float(np.mean(g))
    b_mean = float(np.mean(b))

    # 1. Kompensasi atenuasi kanal R & B berbasis kanal G
    r_comp = np.clip(r + alpha_rb * (g_mean - r_mean) * (1.0 - r) * g, 0.0, 1.0)
    b_comp = np.clip(b + alpha_rb * (g_mean - b_mean) * (1.0 - b) * g, 0.0, 1.0)

    # 2. Rata-rata global & lokal (box blur)
    r_glob, g_glob, b_glob = float(np.mean(r_comp)), g_mean, float(np.mean(b_comp))
    r_loc = _box_blur_2d(r_comp, radius)
    g_loc = _box_blur_2d(g, radius)
    b_loc = _box_blur_2d(b_comp, radius)

    # 3. Gabungkan rata-rata terbobot adaptif
    r_theta = alpha * r_glob + (1.0 - alpha) * r_loc
    g_theta = alpha * g_glob + (1.0 - alpha) * g_loc
    b_theta = alpha * b_glob + (1.0 - alpha) * b_loc

    m = (r_theta + g_theta + b_theta) / 3.0

    r_out = np.clip(r_comp * (m / (r_theta + EPS)), 0.0, 1.0)
    g_out = np.clip(g * (m / (g_theta + EPS)), 0.0, 1.0)
    b_out = np.clip(b_comp * (m / (b_theta + EPS)), 0.0, 1.0)

    return np.stack([r_out, g_out, b_out], axis=-1)


# ==============================================================================
# 3. TAHAP 2: MULTI-SCALE RETINEX (MSR) - DOMAIN ILUMINASI
# ==============================================================================

def step_retinex(
    intensity_2d: np.ndarray,
    sigmas: tuple[float, ...] = (15.0, 80.0, 250.0),
) -> np.ndarray:
    """Multi-Scale Retinex pada kanal intensitas."""
    msr = np.zeros_like(intensity_2d, dtype=np.float64)
    w_weight = 1.0 / len(sigmas)

    log_i = np.log(intensity_2d + EPS)
    for sigma in sigmas:
        blur = _gaussian_blur_2d(intensity_2d, sigma)
        ssr = log_i - np.log(blur + EPS)
        msr += w_weight * ssr

    i_min, i_max = float(np.min(msr)), float(np.max(msr))
    if i_max - i_min > EPS:
        msr_norm = (msr - i_min) / (i_max - i_min)
    else:
        msr_norm = np.clip(msr, 0.0, 1.0)
    return msr_norm


# ==============================================================================
# 4. TAHAP 3: 2D DWT DENOISING & SHARPENING - DOMAIN FREKUENSI
# ==============================================================================

def _dwt2_haar(img_2d: np.ndarray):
    """Dekomposisi 2D Haar Wavelet menjadi 4 sub-band (LL, LH, HL, HH)."""
    h, w = img_2d.shape
    h_even, w_even = h - (h % 2), w - (w % 2)
    img = img_2d[:h_even, :w_even]

    a = img[0::2, 0::2]
    b = img[0::2, 1::2]
    c = img[1::2, 0::2]
    d = img[1::2, 1::2]

    ll = (a + b + c + d) / 2.0
    lh = (a + b - c - d) / 2.0
    hl = (a - b + c - d) / 2.0
    hh = (a - b - c + d) / 2.0
    return ll, lh, hl, hh, (h, w)


def _idwt2_haar(
    ll: np.ndarray,
    lh: np.ndarray,
    hl: np.ndarray,
    hh: np.ndarray,
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """Rekonstruksi kembali Inverse 2D Haar Wavelet (IDWT)."""
    h_even, w_even = ll.shape[0] * 2, ll.shape[1] * 2
    out = np.zeros((h_even, w_even), dtype=np.float64)

    a = (ll + lh + hl + hh) / 2.0
    b = (ll + lh - hl - hh) / 2.0
    c = (ll - lh + hl - hh) / 2.0
    d = (ll - lh - hl + hh) / 2.0

    out[0::2, 0::2] = a
    out[0::2, 1::2] = b
    out[1::2, 0::2] = c
    out[1::2, 1::2] = d

    target_h, target_w = orig_shape
    if target_h > h_even or target_w > w_even:
        res = np.zeros((target_h, target_w), dtype=np.float64)
        res[:h_even, :w_even] = out
        if target_h > h_even:
            res[h_even:, :w_even] = out[-1:, :]
        if target_w > w_even:
            res[:h_even, w_even:] = out[:, -1:]
        if target_h > h_even and target_w > w_even:
            res[h_even:, w_even:] = out[-1:, -1:]
        return res
    return out


def step_dwt_denoise_sharpen(
    intensity_2d: np.ndarray,
    gain_high: float = 1.4,
    sharpen_s: float = 0.5,
) -> np.ndarray:
    """Pembersihan noise sub-band frekuensi tinggi & penajaman sub-band LL."""
    ll, lh, hl, hh, orig_shape = _dwt2_haar(intensity_2d)

    # 1. Soft-Thresholding Denoising (Donoho Robust Estimator)
    median_hh = float(np.median(np.abs(hh)))
    sigma_noise = median_hh / 0.6745
    t_thresh = sigma_noise * np.sqrt(2.0 * np.log(hh.size + 1e-8))

    def soft_thresh(coeff: np.ndarray) -> np.ndarray:
        return np.sign(coeff) * np.maximum(np.abs(coeff) - t_thresh, 0.0)

    lh_clean = gain_high * soft_thresh(lh)
    hl_clean = gain_high * soft_thresh(hl)
    hh_clean = gain_high * soft_thresh(hh)

    # 2. Sharpening Unsharp Masking pada sub-band LL
    ll_blur = _gaussian_blur_2d(ll, sigma=1.0)
    ll_enh = ll + sharpen_s * (ll - ll_blur)

    # 3. IDWT Reconstruction
    i_rec = _idwt2_haar(ll_enh, lh_clean, hl_clean, hh_clean, orig_shape)
    return np.clip(i_rec, 0.0, 1.0)


# ==============================================================================
# 5. TAHAP 4: MULTI-SCALE PYRAMIDAL FUSION
# ==============================================================================

def _laplacian_filter(img_2d: np.ndarray) -> np.ndarray:
    """Filter Laplace 3x3 untuk mengukur kerapatan kontras tepi."""
    kernel = np.array(
        [[0.0, 1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    h, w = img_2d.shape
    padded = np.pad(img_2d, ((1, 1), (1, 1)), mode="reflect")
    out = np.zeros_like(img_2d, dtype=np.float64)
    for r in range(3):
        for c in range(3):
            out += kernel[r, c] * padded[r : r + h, c : c + w]
    return np.abs(out)


def _weight_map(rgb_img: np.ndarray) -> np.ndarray:
    """Hitung peta bobot (Weight Maps): Saturasi + Kontras Tepi."""
    r, g, b = rgb_img[..., 0], rgb_img[..., 1], rgb_img[..., 2]
    gray = (r + g + b) / 3.0

    w_sat = np.sqrt(((r - gray) ** 2 + (g - gray) ** 2 + (b - gray) ** 2) / 3.0)
    w_con = _laplacian_filter(gray)

    return w_sat + w_con + EPS


def _downsample(img: np.ndarray) -> np.ndarray:
    return img[::2, ::2]


def _upsample(img: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    h, w = target_shape[:2]
    up = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
    return up[:h, :w]


def step_pyramidal_fusion(
    rgb1: np.ndarray,
    rgb2: np.ndarray,
    levels: int = 3,
) -> np.ndarray:
    """Peleburan Piramida Multi-Skala (Laplacian-Gaussian Pyramid Blending)."""
    w1 = _weight_map(rgb1)
    w2 = _weight_map(rgb2)

    w_sum = w1 + w2
    w1_norm = w1 / w_sum
    w2_norm = w2 / w_sum

    # 1. Piramida Gaussian untuk bobot
    gp_w1, gp_w2 = [w1_norm], [w2_norm]
    for _ in range(levels - 1):
        gp_w1.append(_downsample(gp_w1[-1]))
        gp_w2.append(_downsample(gp_w2[-1]))

    # 2. Piramida Laplacian untuk citra
    lp_img1, lp_img2 = [], []
    curr1, curr2 = rgb1.copy(), rgb2.copy()

    for _ in range(levels - 1):
        down1, down2 = _downsample(curr1), _downsample(curr2)
        up1, up2 = _upsample(down1, curr1.shape), _upsample(down2, curr2.shape)

        lp_img1.append(curr1 - up1)
        lp_img2.append(curr2 - up2)
        curr1, curr2 = down1, down2

    lp_img1.append(curr1)
    lp_img2.append(curr2)

    # 3. Peleburan piramida
    fused_lp = []
    for l_idx in range(levels):
        w1_l = np.expand_dims(gp_w1[l_idx], axis=-1)
        w2_l = np.expand_dims(gp_w2[l_idx], axis=-1)
        fused_lp.append(w1_l * lp_img1[l_idx] + w2_l * lp_img2[l_idx])

    # 4. Rekonstruksi citra akhir
    curr_fused = fused_lp[-1]
    for l_idx in range(levels - 2, -1, -1):
        up_fused = _upsample(curr_fused, fused_lp[l_idx].shape)
        curr_fused = up_fused + fused_lp[l_idx]

    return np.clip(curr_fused, 0.0, 1.0)


# ==============================================================================
# 6. ANTARMUKA UTAMA (SELARAS DENGAN SGW & CLAHE)
# ==============================================================================

def enhance(
    img: np.ndarray,
    alpha: float = 0.75,
    alpha_rb: float = 1.0,
    radius: int = 10,
    sigmas: tuple[float, ...] = (15.0, 80.0, 250.0),
    gain_high: float = 1.4,
    sharpen_s: float = 0.5,
    levels: int = 3,
) -> tuple[np.ndarray, dict]:
    """Terapkan pipeline hibrida ARW-UIE pada citra float [0, 1].

    Parameter
    ---------
    img : np.ndarray
        Citra float pada rentang [0, 1], shape (H, W, 3).

    Return
    ------
    (out, info)
        out  : citra hasil, float64 [0, 1], shape sama seperti input
        info : dict statistik perubahan (i_mean_before, i_mean_after, i_std_after)
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")

    i_before = img.mean(axis=-1)

    # 1. Tahap AGW (Warna Netral) -> Output 1
    i_agw = step_agw(img, alpha=alpha, alpha_rb=alpha_rb, radius=radius)

    # 2. Ekstraksi kanal intensitas untuk Retinex + DWT
    intensity = i_agw.mean(axis=-1)

    # 3. Tahap Multi-Scale Retinex (Pencahayaan)
    i_msr = step_retinex(intensity, sigmas=sigmas)

    # 4. Tahap 2D DWT (Denoising & Sharpening)
    i_dwt = step_dwt_denoise_sharpen(i_msr, gain_high=gain_high, sharpen_s=sharpen_s)

    # Re-skala kanal warna dengan rasio intensitas baru -> Output 2
    ratio = i_dwt / (intensity + EPS)
    i_enh = np.clip(i_agw * np.expand_dims(ratio, axis=-1), 0.0, 1.0)

    # 5. Pyramidal Fusion (Melebur warna AGW & kontras-detail Retinex+DWT)
    out = step_pyramidal_fusion(i_agw, i_enh, levels=levels)
    i_after = out.mean(axis=-1)

    info = {
        "i_mean_before": float(i_before.mean()),
        "i_mean_after": float(i_after.mean()),
        "i_std_after": float(i_after.std()),
    }
    return out, info


def enhance_file(src, dst, **kwargs) -> tuple[np.ndarray, dict]:
    """Baca `src`, terapkan ARW-UIE, simpan ke `dst`. Mengembalikan (out, info)."""
    out, info = enhance(load(src), **kwargs)
    save(dst, out)
    return out, info


def _self_test() -> None:
    """Uji sifat dasar: koreksi cast & rentang tetap [0, 1]."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.15, 0.55, size=(64, 64))
    img = np.clip(np.stack([base * 0.35, base * 0.95, base * 1.25], axis=-1), 0, 1)

    out, info = enhance(img)
    assert out.shape == img.shape
    assert out.min() >= 0.0 and out.max() <= 1.0

    print("self-test OK")
    print(f"  intensitas rata-rata sebelum : {info['i_mean_before']:.4f}")
    print(f"  intensitas rata-rata sesudah : {info['i_mean_after']:.4f}")
    print(f"  std intensitas sesudah       : {info['i_std_after']:.4f}")


if __name__ == "__main__":
    _self_test()