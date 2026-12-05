"""Adaptive Gray World (AGW) untuk citra bawah air."""
from __future__ import annotations

import numpy as np
from PIL import Image

EPS = 1e-6
DEFAULT_L = 10
DEFAULT_LAMBDA = 0.75
DEFAULT_GAMMA = 1.0


def load(path) -> np.ndarray:
    """Baca citra sebagai float64 RGB pada rentang [0, 1]."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def save(path, img: np.ndarray) -> None:
    """Simpan citra float [0, 1] sebagai PNG 8-bit."""
    arr = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _box_mean_1d(a: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Rata-rata bergerak panjang k sepanjang `axis`, border dicerminkan."""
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
    hi = np.take(c, idx + k, axis=axis)
    lo = np.take(c, idx, axis=axis)
    return (hi - lo) / float(k)


def local_mean(a: np.ndarray, L: int = DEFAULT_L) -> np.ndarray:
    """Rata-rata lokal pada window (2L+1)x(2L+1)."""
    k = 2 * L + 1
    return _box_mean_1d(_box_mean_1d(a, k, axis=0), k, axis=1)


def compensate(img: np.ndarray, gamma: float = DEFAULT_GAMMA):
    """Kompensasi kanal merah dan biru (Eq. 1). Tidak di-clip di tahap ini."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    m_r, m_g, m_b = float(r.mean()), float(g.mean()), float(b.mean())
    r_c = r + gamma * (m_g - m_r) * (1.0 - r) * g
    b_c = b + gamma * (m_g - m_b) * (1.0 - b) * g
    return r_c, g, b_c, (m_r, m_g, m_b)


def enhance(img: np.ndarray, lam: float = DEFAULT_LAMBDA, L: int = DEFAULT_L,
            gamma: float = DEFAULT_GAMMA) -> tuple[np.ndarray, dict]:
    """Terapkan AGW. Mengembalikan (out, info)."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"diharapkan citra (H, W, 3), diterima {img.shape}")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam harus di antara 0 dan 1")

    r_c, g, b_c, means_before = compensate(img, gamma)

    g_bar_global = float(g.mean())
    r_bar_global = float(r_c.mean())
    b_bar_global = float(b_c.mean())

    if lam >= 1.0:
        r_bar = np.full_like(r_c, r_bar_global)
        g_bar = np.full_like(g, g_bar_global)
        b_bar = np.full_like(b_c, b_bar_global)
    else:
        r_loc = local_mean(r_c, L)
        g_loc = local_mean(g, L)
        b_loc = local_mean(b_c, L)
        r_bar = lam * r_bar_global + (1.0 - lam) * r_loc
        g_bar = lam * g_bar_global + (1.0 - lam) * g_loc
        b_bar = lam * b_bar_global + (1.0 - lam) * b_loc

    m = float(((r_bar + g_bar + b_bar) / 3.0).mean())

    r_bar = np.maximum(r_bar, EPS)
    g_bar = np.maximum(g_bar, EPS)
    b_bar = np.maximum(b_bar, EPS)

    out = np.stack([r_c * m / r_bar, g * m / g_bar, b_c * m / b_bar], axis=-1)
    gain_map = np.maximum(np.maximum(m / r_bar, m / g_bar), m / b_bar)
    clip_pct = float(np.mean(np.any(out > 1.0, axis=2)) * 100.0)
    out = np.clip(out, 0.0, 1.0)

    info = {
        "lambda": float(lam),
        "L": int(L),
        "gamma": float(gamma),
        "mean_r0": means_before[0],
        "mean_g0": means_before[1],
        "mean_b0": means_before[2],
        "mean_r_c": r_bar_global,
        "mean_g_c": g_bar_global,
        "mean_b_c": b_bar_global,
        "adaptive_m": m,
        "gain_max": float(gain_map.max()),
        "gain_mean": float(gain_map.mean()),
        "clip_pct": clip_pct,
        "out_mean": float(out.reshape(-1, 3).mean(0).mean()),
        "out_std": float(out.std()),
    }
    return out, info


def enhance_file(src, dst, **kwargs) -> tuple[np.ndarray, dict]:
    out, info = enhance(load(src), **kwargs)
    save(dst, out)
    return out, info


def _reference_gw(img: np.ndarray) -> np.ndarray:
    """GW biasa, ditulis terpisah (loop per kanal) sebagai pembanding uji."""
    chans = []
    means = [float(img[..., c].mean()) for c in range(3)]
    target = sum(means) / 3.0
    for c in range(3):
        gain = target / max(means[c], EPS)
        chans.append(np.clip(img[..., c] * gain, 0.0, 1.0))
    return np.stack(chans, axis=-1)


def _self_test() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.05, 0.9, size=(96, 128))
    img = np.clip(np.stack([base * 0.5, base * 0.95, base * 1.15], axis=-1), 0, 1)

    a, _ = enhance(img, lam=1.0, gamma=0.0)
    b = _reference_gw(img)
    d1 = float(np.abs(a - b).max())

    r_c, g, b_c, _ = compensate(img, 1.0)
    comp = np.stack([r_c, g, b_c], axis=-1)
    d2 = float(np.abs(enhance(img, lam=1.0, gamma=1.0)[0] - _reference_gw(comp)).max())

    out, info = enhance(img, lam=0.75, L=10)
    assert out.shape == img.shape
    assert np.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0

    print("self-test AGW")
    print(f"  lam=1, gamma=0 vs GW           : selisih maks {d1:.2e}  (harus < 1e-9)")
    print(f"  lam=1, gamma=1 vs GW kompensasi: selisih maks {d2:.2e}  (harus < 1e-9)")
    print(f"  lam=0.75 -> mean {info['out_mean']:.4f}, gain_max {info['gain_max']:.2f}, clip {info['clip_pct']:.2f}%")
    assert d1 < 1e-9 and d2 < 1e-9
    print("  OK")


if __name__ == "__main__":
    _self_test()
