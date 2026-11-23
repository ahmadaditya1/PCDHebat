"""Evaluasi MSRCR pada dataset UIEB yang sudah dilabeli.

Alur:
  1. Bangun peta pasangan manual -> reference (berbasis md5 ke folder raw-890,
     karena penamaan manual sudah diberi label sehingga tidak lagi identik).
  2. Untuk tiap citra: MSRCR -> simpan hasil -> hitung 9 metrik.
  3. Tulis CSV per citra, lalu (opsional) ringkasan + grafik.

Jalankan dari root repo:
    # uji kecil (25 citra)
    python src/Metode/msrcr_eval.py --limit 25
    # jalan penuh, lanjut kalau terputus (baris yang sudah ada dilewati)
    python src/Metode/msrcr_eval.py
    # ringkasan + grafik setelah selesai
    python src/Metode/msrcr_eval.py --summary

Output di Dataset/hasil/:
    MSRCR/<nama file manual>.png   citra hasil enhancement
    metrik_msrcr.csv               metrik per citra
    pasangan_manual_reference.csv  peta pasangan yang dipakai
    ringkasan_metrik_msrcr.csv     agregat per kelas + keseluruhan
    grafik_metrik_msrcr.png        grid 3x3, satu subplot per metrik
    contoh_hasil_msrcr.png         perbandingan visual per kelas
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M                       # noqa: E402
from MSRCR import DEFAULT_SIGMAS, enhance, load, save   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
RAW = ROOT / "Dataset" / "raw-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"
OUT_IMG = OUT / "MSRCR"

NAME = re.compile(r"^(?P<id>\d+)(?P<tag>_img_(?P<label>[a-z_]*))?\.png$", re.I)
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = [
    "id", "filename", "filename_ref", "label", "width", "height",
    "mean_before", "mean_after", "std_after",
    "mse", "psnr", "ssim", "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe",
]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pairs(verbose: bool = True) -> list[dict]:
    """Pasangan manual -> reference. Prioritas: md5 -> raw -> reference (akurat)."""
    raw_by_md5 = {}
    for f in sorted(RAW.glob("*.png")):
        raw_by_md5.setdefault(md5_of(f), f.name)

    overrides = {"529": "539.png", "755": "756.png"}
    pairs, unresolved = [], []
    for f in sorted(MANUAL.glob("*.png")):
        m = NAME.match(f.name)
        if not m:
            continue
        pid, label = m.group("id"), (m.group("label") or "")
        key = md5_of(f)
        raw_name, method = raw_by_md5.get(key), "md5"
        if raw_name is None:
            raw_name = overrides.get(pid) or (
                f"{pid}_img_.png" if m.group("tag") else f"{pid}.png"
            )
            method = "nama" if pid not in overrides else "override"
        ref = REF / raw_name
        if not ref.exists():
            unresolved.append(f.name)
            continue
        pairs.append({
            "id": pid, "manual": f.name, "raw": raw_name,
            "ref": ref.name, "label": label, "method": method,
        })

    if verbose:
        per_method = defaultdict(int)
        for p in pairs:
            per_method[p["method"]] += 1
        print(f"pasangan terbentuk: {len(pairs)}  ({dict(per_method)})")
        odd = [p for p in pairs if p["method"] != "md5"]
        for p in odd:
            print(f"  {p['method']:9s} {p['manual']:26s} -> {p['ref']}")
        if unresolved:
            print(f"  TANPA REFERENCE ({len(unresolved)}): {unresolved}")
    return pairs


def write_pairs(pairs: list[dict]) -> None:
    path = OUT / "pasangan_manual_reference.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "manual", "raw", "ref", "label", "method"])
        w.writeheader()
        w.writerows(pairs)


def done_files(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return {row["filename"] for row in csv.DictReader(fh)}


def run(
    pairs: list[dict],
    limit: int | None,
    offset: int,
    csv_path: Path,
    params: dict,
) -> None:
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    done = done_files(csv_path)
    new_file = not csv_path.exists()
    todo = [p for p in pairs if p["manual"] not in done]
    if offset:
        todo = todo[offset:]
    if limit:
        todo = todo[:limit]
    if not todo:
        print("semua citra sudah diproses")
        return

    niqe_model = M.load_niqe_params()
    with open(csv_path, "a" if not new_file else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        if new_file:
            w.writeheader()
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            img = load(MANUAL / p["manual"])
            out, info = enhance(img, **params)
            save(OUT_IMG / p["manual"], out)

            ref = load(REF / p["ref"])
            if ref.shape != img.shape:
                print(f"  lewati {p['manual']}: ukuran beda {img.shape} vs {ref.shape}")
                continue
            skor = M.evaluate_pair(ref, out, niqe_model)

            row = {
                "id": p["id"],
                "filename": p["manual"],
                "filename_ref": p["ref"],
                "label": p["label"],
                "width": img.shape[1],
                "height": img.shape[0],
                "mean_before": round(info["mean_before"], 5),
                "mean_after": round(info["mean_after"], 5),
                "std_after": round(info["std_after"], 5),
            }
            row.update({
                k: (round(skor[k], 5) if math.isfinite(skor[k]) else "inf")
                for k in METRICS
            })
            row["ssim_rgb"] = round(skor["ssim_rgb"], 5)
            w.writerow(row)
            fh.flush()

            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(
                    f"{i}/{len(todo)}  {p['manual']:26s} "
                    f"psnr={skor['psnr']:6.2f} ssim={skor['ssim']:.3f} "
                    f"niqe={skor['niqe']:.2f}  [{rate:.2f}s/citra]"
                )


def summary(csv_path: Path) -> None:
    """Agregat per kelas + keseluruhan, lalu grafik 3x3 dan contoh visual."""
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    if not rows:
        print("CSV kosong")
        return
    for r in rows:
        for k in METRICS:
            r[k] = float(r[k])

    order = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]
    labels = [l for l in order if any(r["label"] == l for r in rows)]
    labels += sorted({r["label"] for r in rows} - set(labels))

    out_rows = []
    for lab in labels + ["SEMUA"]:
        sel = rows if lab == "SEMUA" else [r for r in rows if r["label"] == lab]
        rec = {"label": lab, "n": len(sel)}
        for k in METRICS:
            vals = np.array([r[k] for r in sel], dtype=float)
            vals = vals[np.isfinite(vals)]
            rec[f"{k}_mean"] = round(float(vals.mean()), 5) if vals.size else ""
            rec[f"{k}_median"] = round(float(np.median(vals)), 5) if vals.size else ""
            rec[f"{k}_std"] = round(float(vals.std(ddof=1)), 5) if vals.size > 1 else ""
        out_rows.append(rec)

    with open(OUT / "ringkasan_metrik_msrcr.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print("ringkasan:", OUT / "ringkasan_metrik_msrcr.csv")
    for rec in out_rows:
        print(
            f"  {rec['label']:11s} n={rec['n']:4d}  psnr={rec['psnr_mean']}  "
            f"ssim={rec['ssim_mean']}  uiqm={rec['uiqm_mean']}  niqe={rec['niqe_mean']}"
        )

    plot(out_rows, labels)
    plot_examples(rows)


def plot(summary_rows: list[dict], labels: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    judul = {
        "mse": "MSE (lebih kecil lebih baik)",
        "psnr": "PSNR (dB, lebih besar lebih baik)",
        "ssim": "SSIM",
        "pcqi": "PCQI",
        "uiqm": "UIQM",
        "uciqe": "UCIQE",
        "ag": "AG",
        "ie": "IE (entropy)",
        "niqe": "NIQE (lebih kecil lebih baik)",
    }
    data = {rec["label"]: rec for rec in summary_rows}

    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, k in zip(axes.ravel(), METRICS):
        mean = [data[l][f"{k}_mean"] or 0 for l in labels]
        std = [data[l][f"{k}_std"] or 0 for l in labels]
        bars = ax.bar(
            labels, mean, yerr=std, capsize=3,
            color="#3b6ea5", edgecolor="#183b5c",
        )
        sem = [data[l][f"{k}_mean"] or 0 for l in ["SEMUA"]][0]
        ax.axhline(
            sem, color="#c0392b", linestyle="--", linewidth=1,
            label=f"rata-rata semua: {sem:.4g}",
        )
        ax.set_title(judul[k], fontsize=11)
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for b, v in zip(bars, mean):
            ax.annotate(
                f"{v:.3g}", (b.get_x() + b.get_width() / 2, v),
                ha="center", va="bottom", fontsize=7,
            )
    fig.suptitle(
        "Metrik evaluasi MSRCR per kelas degradasi (UIEB, n=%d)"
        % data["SEMUA"]["n"],
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = OUT / "grafik_metrik_msrcr.png"
    fig.savefig(path, dpi=150)
    print("grafik:", path)


def plot_examples(rows: list[dict]) -> None:
    """Grid perbandingan visual: Input (Manual) | MSRCR | Reference per kelas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]
    labels = [l for l in order if any(r["label"] == l for r in rows)]
    labels += sorted({r["label"] for r in rows} - set(labels))

    # 1 sampel per kelas: citra dengan PSNR paling dekat median kelas
    samples = []
    for lab in labels:
        sel = [r for r in rows if r["label"] == lab]
        if not sel:
            continue
        sel_sorted = sorted(sel, key=lambda x: float(x["psnr"]))
        samples.append(sel_sorted[len(sel_sorted) // 2])

    if not samples:
        return

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Input (Degraded)", "Hasil MSRCR", "Reference (Ground Truth)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=10)

    for row_idx, rec in enumerate(samples):
        fname = rec["filename"]
        fname_ref = rec["filename_ref"]
        lab = rec["label"] or "unlabeled"

        img_in = load(MANUAL / fname)
        img_out = load(OUT_IMG / fname)
        img_ref = load(REF / fname_ref)

        imgs = [img_in, img_out, img_ref]
        captions = [
            f"[{lab}] {fname}",
            f"PSNR: {float(rec['psnr']):.2f} dB | SSIM: {float(rec['ssim']):.3f}\n"
            f"UIQM: {float(rec['uiqm']):.3f} | NIQE: {float(rec['niqe']):.2f}",
            f"Ref: {fname_ref}",
        ]

        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(imgs[col_idx], 0.0, 1.0))
            ax.set_xlabel(captions[col_idx], fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Perbandingan Visual Hasil MSRCR per Kelas Degradasi", fontsize=14, y=0.995
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = OUT / "contoh_hasil_msrcr.png"
    fig.savefig(path, dpi=150)
    print("contoh visual:", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--sigmas", type=float, nargs=3, default=list(DEFAULT_SIGMAS),
                    metavar=("S1", "S2", "S3"))
    ap.add_argument("--alpha", type=float, default=125.0)
    ap.add_argument("--beta", type=float, default=46.0)
    ap.add_argument("--gain", type=float, default=192.0)
    ap.add_argument("--offset-val", dest="offset_val", type=float, default=-30.0)
    ap.add_argument("--low-pct", type=float, default=1.0)
    ap.add_argument("--high-pct", type=float, default=1.0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--csv", default=str(OUT / "metrik_msrcr.csv"))
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if args.summary:
        summary(csv_path)
        return

    params = dict(
        sigmas=tuple(args.sigmas),
        alpha=args.alpha,
        beta=args.beta,
        gain=args.gain,
        offset=args.offset_val,
        low_pct=args.low_pct,
        high_pct=args.high_pct,
    )
    print(
        "parameter: sigmas={} alpha={} beta={} gain={} offset={} clip={}%/{}%".format(
            tuple(args.sigmas), args.alpha, args.beta, args.gain,
            args.offset_val, args.low_pct, args.high_pct,
        )
    )
    pairs = build_pairs()
    write_pairs(pairs)
    run(pairs, args.limit, args.offset, csv_path, params)


if __name__ == "__main__":
    main()
