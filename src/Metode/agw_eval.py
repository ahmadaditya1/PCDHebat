"""Evaluasi Adaptive Gray World (AGW) pada dataset UIEB yang sudah dilabeli.

Menjalankan dua varian sekaligus dalam satu lintasan citra (rata-rata lokal
21x21 dihitung sekali, dipakai kedua nilai lambda):
    lambda = 0,75  ->  Dataset/hasil/agw/        metrik_agw.csv
    lambda = 0,50  ->  Dataset/hasil/agw_l050/   metrik_agw_l050.csv

Alur sama dengan runner metode lain (SGW/CLAHE/MSRCR/DWT):
  1. Bangun peta pasangan manual -> reference berbasis md5 ke folder raw-890.
  2. Untuk tiap citra: AGW -> simpan hasil -> hitung 9 metrik (metrics.py).
  3. Tulis CSV per citra, lalu (opsional) ringkasan + grafik.

Jalankan dari root repo:
    python src/Metode/agw_eval.py --limit 25
    python src/Metode/agw_eval.py                  # jalan penuh, antisantri
    python src/Metode/agw_eval.py --summary        # ringkasan + grafik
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
import metrics as M                              # noqa: E402
import AGW                                       # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
RAW = ROOT / "Dataset" / "raw-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"

NAME = re.compile(r"^(?P<id>\d+)(?P<tag>_img_(?P<label>[a-z_]*))?\.png$", re.I)
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = ["id", "filename", "filename_ref", "label", "width", "height",
          "lambda", "L", "gamma",
          "mean_before", "mean_after", "std_after",
          "mean_r_c", "mean_g_c", "mean_b_c", "adaptive_m", "gain_max", "clip_pct",
          "mse", "psnr", "ssim", "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe"]

# (lambda, tag folder/berkas, nama metode untuk ringkasan)
VARIANTS = [
    (0.75, "", "agw"),
    (0.50, "_l050", "agw_l050"),
]
L_WINDOW = AGW.DEFAULT_L
GAMMA = AGW.DEFAULT_GAMMA


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pairs(verbose: bool = True) -> list[dict]:
    """Pasangan manual -> reference lewat md5 ke folder raw-890 (akurat)."""
    if not hasattr(build_pairs, "_cache"):
        raw_by_md5 = {}
        for f in sorted(RAW.glob("*.png")):
            raw_by_md5.setdefault(md5_of(f), f.name)
        build_pairs._cache = raw_by_md5

    raw_by_md5 = build_pairs._cache
    overrides = {"529": "539.png", "755": "756.png"}
    pairs, unresolved = [], []
    for f in sorted(MANUAL.glob("*.png")):
        m = NAME.match(f.name)
        if not m:
            continue
        pid, label = m.group("id"), (m.group("label") or "")
        raw_name, method = raw_by_md5.get(md5_of(f)), "md5"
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


def run(pairs: list[dict], limit: int | None, offset: int,
        shard: int = 0, shards: int = 1, suffix: str = "") -> None:
    params = M.load_niqe_params()

    if shards > 1:
        pairs = pairs[shard::shards]

    jobs = []
    for lam, tag, name in VARIANTS:
        img_dir = OUT / (f"agw{tag}" if tag else "agw")
        csv_path = OUT / f"metrik_{name}{suffix}.csv"
        img_dir.mkdir(parents=True, exist_ok=True)
        done = done_files(csv_path)
        todo = [p for p in pairs if p["manual"] not in done]
        if offset:
            todo = todo[offset:]
        if limit:
            todo = todo[:limit]
        jobs.append({"lam": lam, "tag": tag, "name": name, "dir": img_dir,
                     "csv": csv_path, "todo": todo, "done_n": len(done)})

    for j in jobs:
        print(f"varian lambda={j['lam']:.2f}: {j['done_n']} selesai, "
              f"{len(j['todo'])} akan diproses")

    todo_names = [p["manual"] for p in jobs[0]["todo"]]
    if not todo_names:
        print("semua citra sudah diproses untuk semua varian")
        return

    files = {j["name"]: open(j["csv"], "a" if j["done_n"] else "w", newline="", encoding="utf-8")
             for j in jobs}
    writers = {}
    for j in jobs:
        w = csv.DictWriter(files[j["name"]], fieldnames=HEADER)
        if not j["done_n"]:
            w.writeheader()
        writers[j["name"]] = w

    by_name = {p["manual"]: p for p in jobs[0]["todo"]}
    t0 = time.time()
    try:
        for i, name in enumerate(todo_names, 1):
            p = by_name[name]
            img = AGW.load(MANUAL / name)
            ref = AGW.load(REF / p["ref"])
            if ref.shape != img.shape:
                print(f"  lewati {name}: ukuran beda {img.shape} vs {ref.shape}")
                continue

            for j in jobs:
                out, info = AGW.enhance(img, lam=j["lam"], L=L_WINDOW, gamma=GAMMA)
                AGW.save(j["dir"] / name, out)
                skor = M.evaluate_pair(ref, out, params)

                row = {
                    "id": p["id"], "filename": name, "filename_ref": p["ref"],
                    "label": p["label"], "width": img.shape[1], "height": img.shape[0],
                    "lambda": j["lam"], "L": L_WINDOW, "gamma": GAMMA,
                    "mean_before": round(float(img.mean()), 5),
                    "mean_after": round(info["out_mean"], 5),
                    "std_after": round(info["out_std"], 5),
                    "mean_r_c": round(info["mean_r_c"], 5),
                    "mean_g_c": round(info["mean_g_c"], 5),
                    "mean_b_c": round(info["mean_b_c"], 5),
                    "adaptive_m": round(info["adaptive_m"], 5),
                    "gain_max": round(info["gain_max"], 4),
                    "clip_pct": round(info["clip_pct"], 3),
                }
                row.update({k: (round(skor[k], 5) if math.isfinite(skor[k]) else "inf")
                            for k in METRICS})
                row["ssim_rgb"] = round(skor["ssim_rgb"], 5)
                writers[j["name"]].writerow(row)
            for fh in files.values():
                fh.flush()

            if i % 10 == 0 or i == len(todo_names):
                rate = (time.time() - t0) / i
                print(f"{i}/{len(todo_names)}  {name:26s} [{rate:.2f}s/citra]", flush=True)
    finally:
        for fh in files.values():
            fh.close()


def summary() -> None:
    for lam, tag, name in VARIANTS:
        csv_path = OUT / f"metrik_{name}.csv"
        if not csv_path.exists():
            continue
        rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
        if not rows:
            continue
        for r in rows:
            for k in METRICS:
                r[k] = float(r[k])

        order = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]
        labels = [x for x in order if any(r["label"] == x for r in rows)]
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

        ringkas = OUT / f"ringkasan_metrik_{name}.csv"
        with open(ringkas, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\nringkasan lambda={lam:.2f}: {ringkas}")
        for rec in out_rows:
            print(f"  {rec['label']:11s} n={rec['n']:4d}  psnr={rec['psnr_mean']}  "
                  f"ssim={rec['ssim_mean']}  uiqm={rec['uiqm_mean']}  niqe={rec['niqe_mean']}")
        plot(out_rows, labels, name, lam)


def plot(summary_rows: list[dict], labels: list[str], name: str, lam: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    judul = {"mse": "MSE (kecil lebih baik)", "psnr": "PSNR (dB)",
             "ssim": "SSIM", "pcqi": "PCQI", "uiqm": "UIQM", "uciqe": "UCIQE",
             "ag": "AG", "ie": "IE (entropy)", "niqe": "NIQE (kecil lebih baik)"}
    data = {rec["label"]: rec for rec in summary_rows}

    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, k in zip(axes.ravel(), METRICS):
        mean = [data[x][f"{k}_mean"] or 0 for x in labels]
        std = [data[x][f"{k}_std"] or 0 for x in labels]
        bars = ax.bar(labels, mean, yerr=std, capsize=3,
                      color="#7a5195", edgecolor="#3f2a4f")
        overall = data["SEMUA"][f"{k}_mean"] or 0
        ax.axhline(overall, color="#c0392b", linestyle="--", linewidth=1,
                   label=f"rata-rata semua: {overall:.4g}")
        ax.set_title(judul[k], fontsize=11)
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for b, v in zip(bars, mean):
            ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7)
    fig.suptitle(f"Metrik evaluasi AGW (lambda={lam:.2f}, L=10) per kelas degradasi "
                 f"(UIEB, n={data['SEMUA']['n']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = OUT / f"grafik_metrik_{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"grafik: {path}")


def merge_shards(suffixes: list[str]) -> None:
    """Gabungkan CSV pecahan (dari run paralel) menjadi CSV utama per varian."""
    for lam, tag, name in VARIANTS:
        rows, seen = [], set()
        for suf in suffixes:
            p = OUT / f"metrik_{name}{suf}.csv"
            if not p.exists():
                continue
            with open(p, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["filename"] in seen:
                        continue
                    seen.add(row["filename"])
                    rows.append(row)
        if not rows:
            continue
        rows.sort(key=lambda r: r["filename"])
        target = OUT / f"metrik_{name}.csv"
        with open(target, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=HEADER)
            w.writeheader()
            w.writerows(rows)
        print(f"gabung lambda={lam:.2f}: {len(rows)} baris -> {target.name}")
        for suf in suffixes:
            p = OUT / f"metrik_{name}{suf}.csv"
            if p.exists():
                p.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--shard", type=int, default=0, help="indeks pecahan (mulai 0)")
    ap.add_argument("--shards", type=int, default=1, help="jumlah pecahan paralel")
    ap.add_argument("--suffix", default="", help="akhiran nama CSV pecahan, mis. _s0")
    ap.add_argument("--merge", nargs="*", default=None,
                    help="gabungkan CSV pecahan dengan akhiran ini, mis. --merge _s0 _s1")
    args = ap.parse_args()

    if args.merge is not None:
        merge_shards(args.merge)
        return
    if args.summary:
        summary()
        return

    pairs = build_pairs()
    write_pairs(pairs)
    run(pairs, args.limit, args.offset, args.shard, args.shards, args.suffix)


if __name__ == "__main__":
    main()
