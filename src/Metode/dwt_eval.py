"""Runner evaluasi DWT-Haar pada UIEB; mendukung checkpoint/resume dan summary."""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M  # noqa: E402
from DWT import enhance, load, save  # noqa: E402
from msrcr_eval import build_pairs  # noqa: E402 -- pairing MD5 yang tervalidasi

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"
OUT_IMG = OUT / "DWT"
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = ["id", "filename", "filename_ref", "label", "width", "height",
          "mean_before", "mean_after", "std_after", "threshold_mean",
          "mse", "psnr", "ssim", "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe"]
ORDER = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]


def _done(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return {r["filename"] for r in csv.DictReader(fh)}


def run(pairs: list[dict], csv_path: Path, limit: int | None, offset: int, params: dict) -> None:
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    todo = [p for p in pairs if p["manual"] not in _done(csv_path)]
    if offset:
        todo = todo[offset:]
    if limit:
        todo = todo[:limit]
    if not todo:
        print("semua citra sudah diproses")
        return
    fresh = not csv_path.exists()
    niqe_model = M.load_niqe_params()
    with open(csv_path, "w" if fresh else "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        if fresh:
            writer.writeheader()
        started = time.time()
        for i, p in enumerate(todo, 1):
            img = load(MANUAL / p["manual"])
            ref = load(REF / p["ref"])
            if img.shape != ref.shape:
                print(f"lewati {p['manual']}: ukuran {img.shape} != {ref.shape}")
                continue
            out, info = enhance(img, **params)
            save(OUT_IMG / p["manual"], out)
            scores = M.evaluate_pair(ref, out, niqe_model)
            row = {"id": p["id"], "filename": p["manual"], "filename_ref": p["ref"],
                   "label": p["label"], "width": img.shape[1], "height": img.shape[0]}
            row.update({k: round(info[k], 5) for k in ("mean_before", "mean_after", "std_after", "threshold_mean")})
            row.update({k: round(scores[k], 5) if math.isfinite(scores[k]) else "inf" for k in METRICS})
            row["ssim_rgb"] = round(scores["ssim_rgb"], 5)
            writer.writerow(row); fh.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} {p['manual']:26s} psnr={scores['psnr']:.2f} ssim={scores['ssim']:.3f} niqe={scores['niqe']:.2f} [{(time.time()-started)/i:.2f}s/citra]")


def _read_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in METRICS:
            r[key] = float(r[key])
    return rows


def summary(csv_path: Path) -> None:
    rows = _read_rows(csv_path)
    if not rows:
        print("CSV kosong"); return
    labels = [x for x in ORDER if any(r["label"] == x for r in rows)]
    labels += sorted({r["label"] for r in rows} - set(labels))
    totals = []
    for label in labels + ["SEMUA"]:
        selected = rows if label == "SEMUA" else [r for r in rows if r["label"] == label]
        rec = {"label": label, "n": len(selected)}
        for key in METRICS:
            v = np.asarray([r[key] for r in selected], dtype=float); v = v[np.isfinite(v)]
            rec.update({f"{key}_mean": round(float(v.mean()), 5) if v.size else "",
                        f"{key}_median": round(float(np.median(v)), 5) if v.size else "",
                        f"{key}_std": round(float(v.std(ddof=1)), 5) if v.size > 1 else ""})
        totals.append(rec)
    out_csv = OUT / "ringkasan_metrik_dwt.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=totals[0].keys()); writer.writeheader(); writer.writerows(totals)
    print("ringkasan:", out_csv)
    _plot(totals, labels); _examples(rows, labels)


def _plot(totals: list[dict], labels: list[str]) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {r["label"]: r for r in totals}
    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, key in zip(axes.ravel(), METRICS):
        means = [data[x][f"{key}_mean"] or 0 for x in labels]
        stds = [data[x][f"{key}_std"] or 0 for x in labels]
        ax.bar(labels, means, yerr=stds, capsize=3, color="#376f9f")
        ax.axhline(data["SEMUA"][f"{key}_mean"] or 0, color="#c0392b", ls="--", lw=1)
        ax.set_title(key.upper()); ax.tick_params(axis="x", rotation=35, labelsize=8); ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"Metrik evaluasi DWT-Haar per kelas (UIEB, n={data['SEMUA']['n']})")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(OUT / "grafik_metrik_dwt.png", dpi=150); plt.close(fig)


def _examples(rows: list[dict], labels: list[str]) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    samples = [sorted([r for r in rows if r["label"] == lab], key=lambda r: r["psnr"])[len([r for r in rows if r["label"] == lab]) // 2] for lab in labels]
    fig, axes = plt.subplots(len(samples), 3, figsize=(12, 3.2 * len(samples)), squeeze=False)
    for j, title in enumerate(("Input (degraded)", "Hasil DWT-Haar", "Reference")):
        axes[0, j].set_title(title)
    for i, row in enumerate(samples):
        imgs = (load(MANUAL / row["filename"]), load(OUT_IMG / row["filename"]), load(REF / row["filename_ref"]))
        for j, img in enumerate(imgs):
            axes[i, j].imshow(img); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[i, 0].set_xlabel(f"[{row['label']}] {row['filename']}")
        axes[i, 1].set_xlabel(f"PSNR {row['psnr']:.2f} | SSIM {row['ssim']:.3f}\nUIQM {row['uiqm']:.3f} | NIQE {row['niqe']:.2f}")
    fig.tight_layout(); fig.savefig(OUT / "contoh_hasil_dwt.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--wavelet", default="haar"); ap.add_argument("--gain", type=float, default=1.4)
    ap.add_argument("--level", type=int, default=1); ap.add_argument("--clip-pct", type=float, default=1.0)
    ap.add_argument("--summary", action="store_true"); ap.add_argument("--csv", default=str(OUT / "metrik_dwt.csv"))
    args = ap.parse_args(); csv_path = Path(args.csv)
    if args.summary: summary(csv_path); return
    params = dict(wavelet=args.wavelet, gain=args.gain, level=args.level, clip_pct=args.clip_pct)
    # Peta pairing bersama sudah tersedia di Dataset/hasil/. Jangan tulis ulang
    # supaya menjalankan metode baru tidak mengubah artefak metode terdahulu.
    print("parameter:", params); pairs = build_pairs()
    run(pairs, csv_path, args.limit, args.offset, params)


if __name__ == "__main__":
    main()
