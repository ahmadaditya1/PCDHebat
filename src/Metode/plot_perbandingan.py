from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Dataset" / "hasil"

METHOD_FILES: dict[str, Path] = {
    "AGW": OUT / "ringkasan_metrik_agw.csv",
    "MSRCR": OUT / "ringkasan_metrik_msrcr.csv",
    "DWT": OUT / "ringkasan_metrik_dwt.csv",
    "DWT+AGW": OUT / "ringkasan_metrik_agw_dwt.csv",
    "ARW-UIE": OUT / "ringkasan_metrik_arw_uie.csv",
}

METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
JUDUL = {
    "mse": "MSE (lebih kecil lebih baik)",
    "psnr": "PSNR (dB, lebih besar lebih baik)",
    "ssim": "SSIM (lebih besar lebih baik)",
    "pcqi": "PCQI (lebih besar lebih baik)",
    "uiqm": "UIQM (lebih besar lebih baik)",
    "uciqe": "UCIQE (lebih besar lebih baik)",
    "ag": "AG (lebih besar lebih baik)",
    "ie": "IE / Entropy (lebih besar lebih baik)",
    "niqe": "NIQE (lebih kecil lebih baik)",
}

CATEGORY_ORDER = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]
COLORS = ["#7f8c8d", "#2980b9", "#27ae60", "#f39c12", "#c0392b"]


def load_all_summaries() -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    for method, path in METHOD_FILES.items():
        if not path.exists():
            print(f"[PERINGATAN] File tidak ditemukan, dilewati: {path.name}")
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            data[method] = {row["label"]: row for row in csv.DictReader(fh)}
    return data


def get_ordered_categories(data: dict[str, dict[str, dict]]) -> list[str]:
    found = set()
    for by_label in data.values():
        found.update(k for k in by_label.keys() if k != "SEMUA")
    ordered = [c for c in CATEGORY_ORDER if c in found]
    ordered += sorted(found - set(ordered))
    return ordered


def plot_overall(data: dict[str, dict[str, dict]]) -> None:
    """Gambar 1: Perbandingan rata-rata keseluruhan (baris 'SEMUA')."""
    methods = [m for m in data if "SEMUA" in data[m]]
    if not methods:
        print("[PERINGATAN] Baris 'SEMUA' tidak ditemukan di CSV.")
        return

    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, k in zip(axes.ravel(), METRICS):
        means = [float(data[m]["SEMUA"].get(f"{k}_mean") or 0.0) for m in methods]
        stds = [float(data[m]["SEMUA"].get(f"{k}_std") or 0.0) for m in methods]

        bars = ax.bar(
            methods,
            means,
            yerr=stds,
            capsize=3,
            color=COLORS[: len(methods)],
            edgecolor="#1e272e",
            linewidth=0.8,
        )
        ax.set_title(JUDUL[k], fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=20, labelsize=9)
        ax.grid(axis="y", alpha=0.25)

        for b, v in zip(bars, means):
            ax.annotate(
                f"{v:.3g}",
                (b.get_x() + b.get_width() / 2.0, v),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        "Perbandingan Rata-Rata Keseluruhan 9 Metrik Evaluasi Antar-Metode",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = OUT / "grafik_perbandingan_keseluruhan.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Gambar 1 tersimpan:", out_path)


def plot_by_category(data: dict[str, dict[str, dict]], categories: list[str]) -> None:
    """Gambar 2: Perbandingan per kategori degradasi untuk setiap metode."""
    methods = list(data.keys())
    if not methods or not categories:
        print("[PERINGATAN] Data metode atau kategori kosong.")
        return

    n_cat = len(categories)
    n_met = len(methods)
    x = np.arange(n_cat)
    bar_w = 0.82 / n_met

    fig, axes = plt.subplots(3, 3, figsize=(19, 12.5))
    for ax, k in zip(axes.ravel(), METRICS):
        for idx, m in enumerate(methods):
            offset = (idx - (n_met - 1) / 2.0) * bar_w
            vals = [
                float(data[m][cat].get(f"{k}_mean") or 0.0) if cat in data[m] else 0.0
                for cat in categories
            ]

            bars = ax.bar(
                x + offset,
                vals,
                width=bar_w * 0.92,
                label=m,
                color=COLORS[idx % len(COLORS)],
                edgecolor="#1e272e",
                linewidth=0.5,
            )

            for b, v in zip(bars, vals):
                if v > 0:
                    ax.annotate(
                        f"{v:.2g}",
                        (b.get_x() + b.get_width() / 2.0, v),
                        ha="center",
                        va="bottom",
                        fontsize=5.8,
                        rotation=90,
                    )

        ax.set_title(JUDUL[k], fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=25, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=n_met,
        frameon=True,
        fontsize=10,
    )

    fig.suptitle(
        "Perbandingan 9 Metrik Evaluasi per Kategori Degradasi & Metode",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    out_path = OUT / "grafik_perbandingan_per_kategori.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Gambar 2 tersimpan:", out_path)


def main() -> None:
    data = load_all_summaries()
    if not data:
        print("Tidak ada file ringkasan_metrik_*.csv yang ditemukan di:", OUT)
        return

    categories = get_ordered_categories(data)
    print(f"Metode terbaca   : {list(data.keys())}")
    print(f"Kategori terbaca : {categories}")

    plot_overall(data)
    plot_by_category(data, categories)


if __name__ == "__main__":
    main()