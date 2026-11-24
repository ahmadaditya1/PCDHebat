"""Evaluasi hibrida AGW-Retinex pada dataset UIEB yang sudah dilabeli.

Alur (sama dengan runner SGW/CLAHE/MSRCR/DWT/AGW/ARW-UIE):
  1. Bangun peta pasangan manual -> reference berbasis md5 ke folder raw-890.
  2. Untuk tiap citra: AGW-Retinex -> simpan hasil -> hitung 9 metrik.
  3. Tulis CSV per citra, lalu (opsional) ringkasan, grafik, contoh visual.

Jalankan dari root repo:
    python src/Metode/agw_retinex_eval.py --limit 25      # smoke test
    python src/Metode/agw_retinex_eval.py                 # jalan penuh (resume)
    python src/Metode/agw_retinex_eval.py --summary       # agregat + grafik
    python src/Metode/agw_retinex_eval.py --compare       # head-to-head antar metode

Jalan paralel (8 proses) lalu gabungkan:
    python src/Metode/agw_retinex_eval.py --shards 8 --shard 0 --suffix _s0
    ...
    python src/Metode/agw_retinex_eval.py --merge _s0 _s1 _s2 _s3 _s4 _s5 _s6 _s7

Output di Dataset/hasil/:
    agw_retinex/<nama file manual>.png  citra hasil enhancement
    metrik_agw_retinex.csv              metrik per citra (19 kolom)
    ringkasan_metrik_agw_retinex.csv    agregat per kelas + keseluruhan
    grafik_metrik_agw_retinex.png       grid 3x3, satu subplot per metrik
    contoh_hasil_agw_retinex.png        grid Input | AGW-Retinex | Reference
    komparasi_metode.csv                agregat semua metode (dari --compare)
    komparasi_menang_per_citra.csv      hitungan menang per citra (dari --compare)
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
import metrics as M                        # noqa: E402
from AGW_Retinex import enhance, load, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
RAW = ROOT / "Dataset" / "raw-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"
OUT_IMG = OUT / "agw_retinex"

NAME = re.compile(r"^(?P<id>\d+)(?P<tag>_img_(?P<label>[a-z_]*))?\.png$", re.I)
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = [
    "id", "filename", "filename_ref", "label", "width", "height",
    "i_mean_before", "i_mean_after", "i_std_after",
    "mse", "psnr", "ssim", "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe",
]
LOWER_BETTER = {"mse", "niqe"}

# metode pembanding: nama di tabel -> berkas CSV agregat
BASELINES = [
    ("SGW", OUT / "metrik_sgw.csv"),
    ("CLAHE-HSI", OUT / "metrik_clahe.csv"),
    ("MSRCR", OUT / "metrik_msrcr.csv"),
    ("DWT-Haar", OUT / "metrik_dwt.csv"),
    ("AGW", OUT / "metrik_agw.csv"),
    ("ARW-UIE", OUT / "metrik_arw_uie.csv"),
]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pairs(verbose: bool = True) -> list[dict]:
    """Pasangan manual -> reference lewat md5 ke folder raw-890 (akurat)."""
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


def run(pairs: list[dict], limit: int | None, offset: int, csv_path: Path,
        shard: int = 0, shards: int = 1) -> None:
    OUT_IMG.mkdir(parents=True, exist_ok=True)

    if shards > 1:
        pairs = pairs[shard::shards]

    done = done_files(csv_path)
    todo = [p for p in pairs if p["manual"] not in done]
    if offset:
        todo = todo[offset:]
    if limit:
        todo = todo[:limit]
    print(f"{len(done)} selesai, {len(todo)} akan diproses -> {csv_path.name}")
    if not todo:
        return

    params = M.load_niqe_params()
    new_file = not csv_path.exists()
    with open(csv_path, "a" if not new_file else "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        if new_file:
            w.writeheader()
        t0 = time.time()
        for i, p in enumerate(todo, 1):
            img = load(MANUAL / p["manual"])
            out, info = enhance(img)
            save(OUT_IMG / p["manual"], out)

            ref = load(REF / p["ref"])
            if ref.shape != img.shape:
                print(f"  lewati {p['manual']}: ukuran beda {img.shape} vs {ref.shape}")
                continue
            skor = M.evaluate_pair(ref, out, params)

            row = {
                "id": p["id"],
                "filename": p["manual"],
                "filename_ref": p["ref"],
                "label": p["label"],
                "width": img.shape[1],
                "height": img.shape[0],
                "i_mean_before": round(info["i_mean_before"], 5),
                "i_mean_after": round(info["i_mean_after"], 5),
                "i_std_after": round(info["i_std_after"], 5),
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
                    f"niqe={skor['niqe']:.2f}  [{rate:.2f}s/citra]",
                    flush=True,
                )


def summary(csv_path: Path) -> None:
    """Agregat per kelas + keseluruhan, lalu grafik 3x3 & contoh visual."""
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

    ringkas = OUT / "ringkasan_metrik_agw_retinex.csv"
    with open(ringkas, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print("ringkasan:", ringkas)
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
        bars = ax.bar(labels, mean, yerr=std, capsize=3,
                      color="#2f8f83", edgecolor="#123f39")
        sem = data["SEMUA"][f"{k}_mean"] or 0
        ax.axhline(sem, color="#c0392b", linestyle="--", linewidth=1,
                   label=f"rata-rata semua: {sem:.4g}")
        ax.set_title(judul[k], fontsize=11)
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)
        for b, v in zip(bars, mean):
            ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=7)
    fig.suptitle("Metrik evaluasi AGW-Retinex per kelas degradasi (UIEB, n=%d)"
                 % data["SEMUA"]["n"], fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = OUT / "grafik_metrik_agw_retinex.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("grafik:", path)


def plot_examples(rows: list[dict]) -> None:
    """Grid perbandingan visual: Input (Manual) | AGW-Retinex | Reference per kelas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]
    labels = [l for l in order if any(r["label"] == l for r in rows)]
    labels += sorted({r["label"] for r in rows} - set(labels))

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

    col_titles = ["Input (Degraded)", "Hasil AGW-Retinex", "Reference (Ground Truth)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight="bold", pad=10)

    for row_idx, rec in enumerate(samples):
        fname, fname_ref = rec["filename"], rec["filename_ref"]
        lab = rec["label"] or "unlabeled"
        imgs = [load(MANUAL / fname), load(OUT_IMG / fname), load(REF / fname_ref)]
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

    fig.suptitle("Perbandingan Visual Hasil AGW-Retinex per Kelas Degradasi",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = OUT / "contoh_hasil_agw_retinex.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("contoh visual:", path)


def _read_metric_rows(path: Path) -> dict[str, dict[str, float]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["filename"]: {k: float(row[k]) for k in METRICS}
                for row in csv.DictReader(fh)}


def compare() -> None:
    """Tabel agregat semua metode + hitungan menang per citra AGW-Retinex."""
    mine_path = OUT / "metrik_agw_retinex.csv"
    if not mine_path.exists():
        print(f"{mine_path.name} belum ada")
        return
    mine = _read_metric_rows(mine_path)

    methods = [("AGW-Retinex", mine)] + [
        (name, _read_metric_rows(path)) for name, path in BASELINES if path.exists()
    ]

    with open(OUT / "komparasi_metode.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metode", "n"] + list(METRICS))
        for name, rows in methods:
            n = len(rows)
            means = [f"{np.mean([r[k] for r in rows.values()]):.5f}" for k in METRICS]
            w.writerow([name, n] + means)
    print("\nagregat SEMUA (Dataset/hasil/komparasi_metode.csv)")
    print(f"{'metode':12s}{'n':>6s}" + "".join(f"{k:>10s}" for k in METRICS))
    for name, rows in methods:
        means = [np.mean([r[k] for r in rows.values()]) for k in METRICS]
        print(f"{name:12s}{len(rows):6d}" + "".join(f"{v:10.5f}" for v in means))

    win_rows = []
    for base_name, base in [(b, dict(_read_metric_rows(p))) for b, p in BASELINES
                            if p.exists()]:
        common = sorted(set(mine) & set(base))
        for k in METRICS:
            a = np.array([mine[f][k] for f in common])
            b = np.array([base[f][k] for f in common])
            if k in LOWER_BETTER:
                win = int(np.sum(a < b))
                tie = int(np.sum(a == b))
            else:
                win = int(np.sum(a > b))
                tie = int(np.sum(a == b))
            win_rows.append({
                "baseline": base_name, "metric": k, "n": len(common),
                "menang_agw_retinex": win,
                "menang_baseline": len(common) - win - tie,
                "seri": tie,
            })

    with open(OUT / "komparasi_menang_per_citra.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(win_rows[0]))
        w.writeheader()
        w.writerows(win_rows)

    print("\nmenang per citra (Dataset/hasil/komparasi_menang_per_citra.csv)")
    for base_name, _ in [(b, p) for b, p in BASELINES if p.exists()]:
        sel = [r for r in win_rows if r["baseline"] == base_name]
        print(f"  vs {base_name:10s} " + "  ".join(
            f"{r['metric']}={r['menang_agw_retinex']}/{r['n']}" for r in sel))


def merge_shards(suffixes: list[str]) -> None:
    """Gabungkan CSV pecahan (dari run paralel) menjadi CSV utama."""
    rows, seen = [], set()
    for suf in suffixes:
        p = OUT / f"metrik_agw_retinex{suf}.csv"
        if not p.exists():
            print(f"  lewati {p.name} (tidak ada)")
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["filename"] in seen:
                    continue
                seen.add(row["filename"])
                rows.append(row)
    if not rows:
        return
    rows.sort(key=lambda r: r["filename"])
    target = OUT / "metrik_agw_retinex.csv"
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"gabung: {len(rows)} baris -> {target.name}")
    for suf in suffixes:
        p = OUT / f"metrik_agw_retinex{suf}.csv"
        if p.exists():
            p.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--csv", default=str(OUT / "metrik_agw_retinex.csv"))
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
        summary(Path(args.csv))
        return
    if args.compare:
        compare()
        return

    pairs = build_pairs()
    write_pairs(pairs)
    csv_path = Path(args.csv)
    if args.suffix:
        csv_path = csv_path.with_name(csv_path.stem + args.suffix + csv_path.suffix)
    run(pairs, args.limit, args.offset, csv_path, args.shard, args.shards)


if __name__ == "__main__":
    main()
