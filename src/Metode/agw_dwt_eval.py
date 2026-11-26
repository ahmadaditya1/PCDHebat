"""Evaluasi hibrida AGW + 2D DWT pada dataset UIEB yang sudah dilabeli.

Alur sama dengan runner metode lain (SGW/AGW/CLAHE/MSRCR/DWT/AGW-Retinex):
  1. Bangun peta pasangan manual -> reference berbasis md5 ke folder raw-890.
  2. Untuk tiap citra: AGW -> DWT -> simpan hasil -> hitung 9 metrik.
  3. Tulis CSV per citra, lalu (opsional) ringkasan + grafik.

Jalankan dari root repo:
    python src/Metode/agw_dwt_eval.py --limit 25
    python src/Metode/agw_dwt_eval.py                 # jalan penuh, antisantri
    python src/Metode/agw_dwt_eval.py --summary       # ringkasan + grafik
    python src/Metode/agw_dwt_eval.py --ablation      # ablasi 60 citra
    python src/Metode/agw_dwt_eval.py --shards 8 --shard 0 --suffix _s0
    python src/Metode/agw_dwt_eval.py --merge _s0 _s1 _s2 _s3 _s4 _s5 _s6 _s7

Output di Dataset/hasil/:
    agw_dwt/<nama file manual>.png   citra hasil
    metrik_agw_dwt.csv               metrik per citra
    ringkasan_metrik_agw_dwt.csv     agregat per kelas + keseluruhan
    grafik_metrik_agw_dwt.png        grid 3x3
    ablation_agw_dwt.csv             hasil ablasi varian (60 citra)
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
from AGW_DWT import (DEFAULT_CLIP, DEFAULT_GAIN, DEFAULT_L, DEFAULT_LAMBDA,
                     enhance, load, save)  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
RAW = ROOT / "Dataset" / "raw-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"
OUT_IMG = OUT / "agw_dwt"
CSV_NAME = "metrik_agw_dwt"

NAME = re.compile(r"^(?P<id>\d+)(?P<tag>_img_(?P<label>[a-z_]*))?\.png$", re.I)
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = ["id", "filename", "filename_ref", "label", "width", "height",
          "lambda", "L", "gamma", "gain", "clip_pct", "variant",
          "mean_before", "mean_after", "std_after",
          "v_mean_before", "v_mean_after", "v_std_before", "v_std_after",
          "threshold_mean", "ratio_max", "clip_pct_out",
          "mse", "psnr", "ssim", "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe"]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pairs(verbose: bool = True) -> list[dict]:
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

    OUT_IMG.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"{CSV_NAME}{suffix}.csv"
    done = done_files(csv_path)
    todo = [p for p in pairs if p["manual"] not in done]
    if offset:
        todo = todo[offset:]
    if limit:
        todo = todo[:limit]
    print(f"{len(done)} selesai, {len(todo)} akan diproses")
    if not todo:
        return

    new_file = not csv_path.exists()
    with open(csv_path, "a" if not new_file else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        if new_file:
            w.writeheader()
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            img = load(MANUAL / p["manual"])
            ref = load(REF / p["ref"])
            if ref.shape != img.shape:
                print(f"  lewati {p['manual']}: ukuran beda {img.shape} vs {ref.shape}")
                continue

            out, info = enhance(img, lam=DEFAULT_LAMBDA, L=DEFAULT_L, gamma=1.0,
                                gain=DEFAULT_GAIN, clip_pct=DEFAULT_CLIP)
            save(OUT_IMG / p["manual"], out)
            skor = M.evaluate_pair(ref, out, params)

            row = {
                "id": p["id"], "filename": p["manual"], "filename_ref": p["ref"],
                "label": p["label"], "width": img.shape[1], "height": img.shape[0],
                "lambda": info["lambda"], "L": info["L"], "gamma": info["gamma"],
                "gain": info["gain"], "clip_pct": info["clip_pct"],
                "variant": info["variant"],
                "mean_before": round(info["mean_before"], 5),
                "mean_after": round(info["mean_after"], 5),
                "std_after": round(info["std_after"], 5),
                "v_mean_before": round(info["v_mean_before"], 5),
                "v_mean_after": round(info["v_mean_after"], 5),
                "v_std_before": round(info["v_std_before"], 5),
                "v_std_after": round(info["v_std_after"], 5),
                "threshold_mean": round(info["threshold_mean"], 5),
                "ratio_max": round(info["ratio_max"], 4),
                "clip_pct_out": round(info["clip_pct_out"], 3),
            }
            row.update({k: (round(skor[k], 5) if math.isfinite(skor[k]) else "inf")
                        for k in METRICS})
            row["ssim_rgb"] = round(skor["ssim_rgb"], 5)
            w.writerow(row)
            fh.flush()

            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"{i}/{len(todo)}  {p['manual']:26s} psnr={skor['psnr']:6.2f} "
                      f"ssim={skor['ssim']:.3f} niqe={skor['niqe']:.2f} [{rate:.2f}s/citra]",
                      flush=True)


def summary() -> None:
    csv_path = OUT / f"{CSV_NAME}.csv"
    if not csv_path.exists():
        print(f"{csv_path.name} belum ada")
        return
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    if not rows:
        return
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

    ringkas = OUT / f"ringkasan_{CSV_NAME}.csv"
    with open(ringkas, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"ringkasan: {ringkas}")
    for rec in out_rows:
        print(f"  {rec['label']:11s} n={rec['n']:4d}  psnr={rec['psnr_mean']}  "
              f"ssim={rec['ssim_mean']}  pcqi={rec['pcqi_mean']}  "
              f"uiqm={rec['uiqm_mean']}  niqe={rec['niqe_mean']}")
    plot(out_rows, labels)


def plot(summary_rows: list[dict], labels: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    judul = {"mse": "MSE (kecil lebih baik)", "psnr": "PSNR (dB)", "ssim": "SSIM",
             "pcqi": "PCQI", "uiqm": "UIQM", "uciqe": "UCIQE", "ag": "AG",
             "ie": "IE (entropy)", "niqe": "NIQE (kecil lebih baik)"}
    data = {rec["label"]: rec for rec in summary_rows}

    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, k in zip(axes.ravel(), METRICS):
        mean = [data[x][f"{k}_mean"] or 0 for x in labels]
        std = [data[x][f"{k}_std"] or 0 for x in labels]
        bars = ax.bar(labels, mean, yerr=std, capsize=3,
                      color="#2f7f6f", edgecolor="#173f37")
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
    fig.suptitle(f"Metrik evaluasi AGW + 2D DWT per kelas degradasi "
                 f"(UIEB, n={data['SEMUA']['n']})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = OUT / f"grafik_{CSV_NAME}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"grafik: {path}")


def merge_shards(suffixes: list[str]) -> None:
    rows, seen = [], set()
    for suf in suffixes:
        p = OUT / f"{CSV_NAME}{suf}.csv"
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["filename"] in seen:
                    continue
                seen.add(row["filename"])
                rows.append(row)
    if not rows:
        print("tidak ada berkas pecahan")
        return
    rows.sort(key=lambda r: r["filename"])
    target = OUT / f"{CSV_NAME}.csv"
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"gabung: {len(rows)} baris -> {target.name}")
    for suf in suffixes:
        p = OUT / f"{CSV_NAME}{suf}.csv"
        if p.exists():
            p.unlink()


def ablation(per_class: int = 10) -> None:
    """Bandingkan varian intensitas vs per-kanal pada `per_class` citra per kelas."""
    params = M.load_niqe_params()
    pairs = build_pairs(verbose=False)
    by_lab = defaultdict(list)
    for p in pairs:
        by_lab[p["label"]].append(p)
    picks = []
    for lab in ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]:
        fs = by_lab.get(lab, [])
        if not fs:
            continue
        step = max(len(fs) // per_class, 1)
        picks += [(lab, p) for p in fs[::step][:per_class]]

    out_rows = []
    for lab, p in picks:
        img = load(MANUAL / p["manual"])
        ref = load(REF / p["ref"])
        for variant in ("intensity", "perchannel"):
            out, info = enhance(img, gain=DEFAULT_GAIN, clip_pct=DEFAULT_CLIP,
                               variant=variant)
            skor = M.evaluate_pair(ref, out, params)
            rec = {"filename": p["manual"], "label": lab, "variant": variant,
                   "color_shift": round(info["color_shift"], 5),
                   "mse": round(skor["mse"], 3), "psnr": round(skor["psnr"], 4),
                   "ssim": round(skor["ssim"], 5), "ssim_rgb": round(skor["ssim_rgb"], 5),
                   "uiqm": round(skor["uiqm"], 4), "uciqe": round(skor["uciqe"], 4)}
            out_rows.append(rec)

    path = OUT / "ablation_agw_dwt.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"ablasi: {path} ({len(picks)} citra x 2 varian)")

    print(f"\n{'varian':12s}{'color_shift':>13s}{'PSNR':>9s}{'SSIM':>9s}{'SSIM RGB':>10s}{'UIQM':>8s}{'UCIQE':>8s}")
    for variant in ("intensity", "perchannel"):
        sel = [r for r in out_rows if r["variant"] == variant]
        print(f"{variant:12s}"
              f"{np.mean([r['color_shift'] for r in sel]):13.5f}"
              f"{np.mean([r['psnr'] for r in sel]):9.3f}"
              f"{np.mean([r['ssim'] for r in sel]):9.4f}"
              f"{np.mean([r['ssim_rgb'] for r in sel]):10.4f}"
              f"{np.mean([r['uiqm'] for r in sel]):8.3f}"
              f"{np.mean([r['uciqe'] for r in sel]):8.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--merge", nargs="*", default=None)
    args = ap.parse_args()

    if args.merge is not None:
        merge_shards(args.merge)
        return
    if args.summary:
        summary()
        return
    if args.ablation:
        ablation()
        return

    pairs = build_pairs()
    write_pairs(pairs)
    run(pairs, args.limit, args.offset, args.shard, args.shards, args.suffix)


if __name__ == "__main__":
    main()
