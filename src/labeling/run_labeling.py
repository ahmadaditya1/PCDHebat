"""Ekstraksi fitur + K-Means + lembar verifikasi visual.

Jalankan dari root repo:
    python src/labeling/run_labeling.py

Output di Dataset/labeling/:
    labels.csv                 fitur, label cluster, kolom manual_label
    centroids.csv              centroid akhir (ruang persentil + median fitur asli)
    verification/<kelas>.jpg   semua anggota cluster, urut dari terdekat ke centroid
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cluster import AXES, CLASSES, run  # noqa: E402
from features import FEATURES, extract  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Dataset" / "raw-890"
OUT = ROOT / "Dataset" / "labeling"
TILE, COLS = (160, 120), 10


def montage(paths, out):
    tiles = []
    for p in paths:
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, TILE, interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (0, 0), (TILE[0], 14), (0, 0, 0), -1)
        cv2.putText(im, p.stem, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        tiles.append(im)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
    grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
    cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out))


def main():
    paths = sorted(RAW.glob("*.png"))
    rows = []
    for i, p in enumerate(paths, 1):
        d = extract(p)
        d["filename"] = p.name
        rows.append(d)
        if i % 100 == 0:
            print(f"fitur {i}/{len(paths)}")

    F = np.array([[r[k] for k in FEATURES] for r in rows])
    labels, centers, dist = run(F)
    for r, lab, d in zip(rows, labels, dist):
        r["cluster"], r["dist_to_centroid"], r["manual_label"] = lab, d, ""

    (OUT / "verification").mkdir(parents=True, exist_ok=True)
    keys = ["filename", *FEATURES, "mean_r", "mean_g", "mean_b",
            "cluster", "dist_to_centroid", "manual_label"]
    with open(OUT / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})

    lab = np.array(labels)
    with open(OUT / "centroids.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "n", *[f"pct_{a}" for a in AXES], *[f"median_{k}" for k in FEATURES]])
        for k, name in enumerate(CLASSES):
            m = lab == name
            w.writerow([name, int(m.sum()), *np.round(centers[k], 3), *np.round(np.median(F[m], 0), 4)])
            order = np.argsort(dist[m])
            montage([paths[i] for i in np.where(m)[0][order]], OUT / "verification" / f"{name}.jpg")
            print(f"{name:18s} n={m.sum():4d}  median={np.round(np.median(F[m], 0), 3)}")


if __name__ == "__main__":
    main()
