"""Tabel perbandingan antar-metode, generik dan otomatis.

Membandingkan lima metode yang dipilih untuk paper dari CSV hasil evaluasi.

Output:
    Dataset/hasil/komparasi_metode.csv
        metode, n, + 9 metrik (+ ssim_rgb bila tersedia)
    Dataset/hasil/komparasi_menang_per_citra.csv
        metode, baseline, metric, n, menang_metode, menang_baseline, seri
        (menang = per citra, dibandingkan dengan baseline AGW)

Jalankan dari root repo:
    python src/Metode/komparasi.py
    python src/Metode/komparasi.py --baseline agw
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Dataset" / "hasil"

METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
LOWER_BETTER = {"mse", "niqe"}
TOL = 1e-9

LABELS = {
    "agw": "AGW (lambda=0.75)",
    "msrcr": "MSRCR",
    "dwt": "DWT-Haar",
    "arw_uie": "ARW-UIE",
    "agw_dwt": "AGW-DWT",
}
ORDER = ["agw_dwt", "agw", "msrcr", "dwt", "arw_uie"]


def read_rows(path: Path) -> dict[str, dict]:
    """filename -> {metrik: float}"""
    rows = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rec = {}
            for k in METRICS + ("ssim_rgb",):
                if k in r and r[k] not in ("", "inf"):
                    try:
                        rec[k] = float(r[k])
                    except ValueError:
                        pass
            if all(k in rec for k in METRICS):
                rows[r["filename"]] = rec
    return rows


def discover() -> list[tuple[str, str, dict]]:
    """[(kunci, nama tampilan, rows)] terurut sesuai ORDER lalu alfabetis."""
    found = []
    for path in sorted(OUT.glob("metrik_*.csv")):
        key = path.stem[len("metrik_"):]
        if key not in LABELS:
            continue
        rows = read_rows(path)
        if rows:
            found.append((key, LABELS.get(key, key.upper()), rows))

    def sort_key(item):
        key = item[0]
        return (ORDER.index(key) if key in ORDER else len(ORDER), key)

    return sorted(found, key=sort_key)


def write_aggregate(methods: list[tuple[str, str, dict]]) -> None:
    extra = "ssim_rgb" if any("ssim_rgb" in next(iter(r.values())) for _, _, r in methods) else None
    cols = list(METRICS) + ([extra] if extra else [])
    path = OUT / "komparasi_metode.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["metode", "n"] + cols)
        for _, name, rows in methods:
            means = []
            for k in cols:
                vals = [r[k] for r in rows.values() if k in r]
                means.append(f"{fmean(vals):.5f}" if vals else "")
            w.writerow([name, len(rows)] + means)

    print(f"\nagregat SEMUA ({path.name})")
    print(f"{'metode':18s}{'n':>6s}" + "".join(f"{k:>10s}" for k in cols))
    for _, name, rows in methods:
        means = []
        for k in cols:
            vals = [r[k] for r in rows.values() if k in r]
            means.append(fmean(vals) if vals else float("nan"))
        print(f"{name:18s}{len(rows):6d}" + "".join(f"{v:10.4f}" for v in means))


def write_wins(methods: list[tuple[str, str, dict]], baseline_key: str) -> None:
    base = next((rows for key, _, rows in methods if key == baseline_key), None)
    if base is None:
        print(f"baseline '{baseline_key}' tidak ditemukan, lewati tabel menang per citra")
        return

    path = OUT / "komparasi_menang_per_citra.csv"
    total = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["metode", "baseline", "metric", "n",
                    "menang_metode", "menang_baseline", "seri"])
        for key, name, rows in methods:
            if key == baseline_key:
                continue
            common = sorted(set(rows) & set(base))
            for k in METRICS:
                win = lose = tie = 0
                for f in common:
                    a, b = rows[f][k], base[f][k]
                    if abs(a - b) <= TOL:
                        tie += 1
                    elif (a < b) if k in LOWER_BETTER else (a > b):
                        win += 1
                    else:
                        lose += 1
                w.writerow([name, LABELS.get(baseline_key, baseline_key.upper()),
                            k, len(common), win, lose, tie])
                total += 1
    print(f"menang per citra: {path.name} ({total} baris, baseline "
          f"{LABELS.get(baseline_key, baseline_key.upper())})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="agw", choices=ORDER, help="metode pembanding (default: agw)")
    args = ap.parse_args()

    methods = discover()
    if not methods:
        print("tidak ada metrik_*.csv")
        return
    print("metode terdeteksi:", ", ".join(name for _, name, _ in methods))
    write_aggregate(methods)
    write_wins(methods, args.baseline)


if __name__ == "__main__":
    main()
