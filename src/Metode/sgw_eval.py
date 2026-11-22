"""Evaluasi Standard Gray World pada dataset UIEB yang sudah dilabeli.

Alur:
  1. Bangun peta pasangan manual -> reference (berbasis md5 ke folder raw-890,
     karena penamaan manual sudah diberi label sehingga tidak lagi identik).
  2. Untuk tiap citra: SGW -> simpan hasil -> hitung 9 metrik.
  3. Tulis CSV per citra, lalu (opsional) ringkasan + grafik.

Jalankan dari root repo:
    # uji kecil (25 citra)
    python src/Metode/sgw_eval.py --limit 25
    # jalan penuh, lanjut kalau terputus (baris yang sudah ada dilewati)
    python src/Metode/sgw_eval.py
    # ringkasan + grafik setelah selesai
    python src/Metode/sgw_eval.py --summary

Output di Dataset/hasil/:
    sgw/<nama file manual>.png      citra hasil enhancement
    metrik_sgw.csv                  metrik per citra
    pasangan_manual_reference.csv   peta pasangan yang dipakai
    ringkasan_metrik_sgw.csv        agregat per kelas + keseluruhan
    grafik_metrik_sgw.png           grid 3x3, satu subplot per metrik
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
import metrics as M          # noqa: E402
from SGW import enhance, load, save   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
RAW = ROOT / "Dataset" / "raw-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"
OUT_IMG = OUT / "sgw"

NAME = re.compile(r"^(?P<id>\d+)(?P<tag>_img_(?P<label>[a-z_]*))?\.png$", re.I)
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = ["id", "filename", "filename_ref", "label", "width", "height",
          "gain_r", "gain_g", "gain_b", "gap_after",
          "mse", "psnr", "ssim", "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe"]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pairs(verbose: bool = True) -> list[dict]:
    """Pasangan manual -> reference. Prioritas: md5 -> raw -> reference (akurat).

    Fallback: cocokkan kode pada nama file, plus tabel override eksplisit untuk
    kasus yang namanya sudah berubah sebelum sempat didokumentasikan.
    """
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
                f"{pid}_img_.png" if m.group("tag") else f"{pid}.png")
            method = "nama" if pid not in overrides else "override"
        ref = REF / raw_name
        if not ref.exists():
            unresolved.append(f.name)
            continue
        pairs.append({"id": pid, "manual": f.name, "raw": raw_name,
                      "ref": ref.name, "label": label, "method": method})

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


def run(pairs: list[dict], limit: int | None, offset: int, csv_path: Path) -> None:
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

    params = M.load_niqe_params()
    with open(csv_path, "a" if not new_file else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        if new_file:
            w.writeheader()
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            img = load(MANUAL / p["manual"])
            out, gains = enhance(img)
            save(OUT_IMG / p["manual"], out)

            ref = load(REF / p["ref"])
            if ref.shape != img.shape:
                print(f"  lewati {p['manual']}: ukuran beda {img.shape} vs {ref.shape}")
                continue
            skor = M.evaluate_pair(ref, out, params)

            row = {"id": p["id"], "filename": p["manual"], "filename_ref": p["ref"],
                   "label": p["label"], "width": img.shape[1], "height": img.shape[0],
                   "gain_r": round(float(gains[0]), 5), "gain_g": round(float(gains[1]), 5),
                   "gain_b": round(float(gains[2]), 5),
                   "gap_after": round(float(np.ptp(out.reshape(-1, 3).mean(0))), 6)}
            row.update({k: (round(skor[k], 5) if math.isfinite(skor[k]) else "inf")
                        for k in METRICS})
            row["ssim_rgb"] = round(skor["ssim_rgb"], 5)
            w.writerow(row)
            fh.flush()

            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"{i}/{len(todo)}  {p['manual']:26s} "
                      f"psnr={skor['psnr']:6.2f} ssim={skor['ssim']:.3f} "
                      f"niqe={skor['niqe']:.2f}  [{rate:.2f}s/citra]")


def summary(csv_path: Path) -> None:
    """Agregat per kelas + keseluruhan, lalu grafik 3x3."""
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

    with open(OUT / "ringkasan_metrik_sgw.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print("ringkasan:", OUT / "ringkasan_metrik_sgw.csv")
    for rec in out_rows:
        print(f"  {rec['label']:11s} n={rec['n']:4d}  psnr={rec['psnr_mean']}  "
              f"ssim={rec['ssim_mean']}  uiqm={rec['uiqm_mean']}  niqe={rec['niqe_mean']}")

    plot(out_rows, labels)


def plot(summary_rows: list[dict], labels: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    judul = {"mse": "MSE (lebih kecil lebih baik)", "psnr": "PSNR (dB, lebih besar lebih baik)",
             "ssim": "SSIM", "pcqi": "PCQI", "uiqm": "UIQM", "uciqe": "UCIQE",
             "ag": "AG", "ie": "IE (entropy)", "niqe": "NIQE (lebih kecil lebih baik)"}
    data = {rec["label"]: rec for rec in summary_rows}

    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, k in zip(axes.ravel(), METRICS):
        mean = [data[l][f"{k}_mean"] or 0 for l in labels]
        std = [data[l][f"{k}_std"] or 0 for l in labels]
        bars = ax.bar(labels, mean, yerr=std, capsize=3,
                      color="#3b6ea5", edgecolor="#183b5c")
        sem = [data[l][f"{k}_mean"] or 0 for l in ["SEMUA"]][0]
        ax.axhline(sem, color="#c0392b", linestyle="--", linewidth=1,
                   label=f"rata-rata semua: {sem:.4g}")
        ax.set_title(judul[k], fontsize=11)
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for b, v in zip(bars, mean):
            ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7)
    fig.suptitle("Metrik evaluasi Standard Gray World per kelas degradasi (UIEB, n=%d)"
                 % data["SEMUA"]["n"], fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = OUT / "grafik_metrik_sgw.png"
    fig.savefig(path, dpi=150)
    print("grafik:", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--csv", default=str(OUT / "metrik_sgw.csv"))
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if args.summary:
        summary(csv_path)
        return

    pairs = build_pairs()
    write_pairs(pairs)
    run(pairs, args.limit, args.offset, csv_path)


if __name__ == "__main__":
    main()
