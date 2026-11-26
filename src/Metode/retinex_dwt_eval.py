"""Runner evaluasi Retinex-DWT UIEB: resume, shard/merge, ringkasan, ablasi."""
from __future__ import annotations

import argparse, csv, hashlib, math, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M
from Retinex_DWT import DEFAULT_CLIP, DEFAULT_GAIN, DEFAULT_SIGMAS, enhance, load, save

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "Dataset" / "manual-890"
RAW = ROOT / "Dataset" / "raw-890"
REF = ROOT / "Dataset" / "reference-890" / "reference-890"
OUT = ROOT / "Dataset" / "hasil"
OUT_IMG = OUT / "retinex_dwt"
CSV_NAME = "metrik_retinex_dwt"
NAME = re.compile(r"^(?P<id>\d+)(?P<tag>_img_(?P<label>[a-z_]*))?\.png$", re.I)
METRICS = ("mse", "psnr", "ssim", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe")
HEADER = ["id", "filename", "filename_ref", "label", "width", "height", "sigmas",
          "gain", "clip_pct", "variant", "mean_before", "mean_after", "std_after",
          "v_mean_before", "v_msr_mean", "v_mean_after", "v_std_before", "v_std_after",
          "threshold_mean", "ratio_max", "clip_pct_out", "mse", "psnr", "ssim",
          "ssim_rgb", "pcqi", "uiqm", "uciqe", "ag", "ie", "niqe"]
ORDER = ["greencast", "bluecast", "hazy", "lowlight", "mixed", "mild"]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pairs(verbose=True) -> list[dict]:
    raw_by_hash = {md5_of(p): p.name for p in sorted(RAW.glob("*.png"))}
    pairs, unresolved = [], []
    for manual in sorted(MANUAL.glob("*.png")):
        match = NAME.match(manual.name)
        if not match:
            continue
        raw = raw_by_hash.get(md5_of(manual))
        ref = REF / raw if raw else None
        if not raw or not ref.exists():
            unresolved.append(manual.name)
            continue
        pairs.append({"id": match.group("id"), "manual": manual.name, "ref": ref.name,
                      "label": match.group("label") or "", "method": "md5"})
    if verbose:
        print(f"pasangan terbentuk: {len(pairs)} (md5={len(pairs)})")
        if unresolved: print(f"tanpa reference ({len(unresolved)}): {unresolved}")
    return pairs


def write_pairs(pairs):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pasangan_manual_reference.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "manual", "ref", "label", "method"])
        w.writeheader(); w.writerows(pairs)


def _done(path):
    if not path.exists(): return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["filename"] for r in csv.DictReader(fh)}


def _process_pair(p, params):
    img, ref = load(MANUAL / p["manual"]), load(REF / p["ref"])
    if img.shape != ref.shape:
        return None
    out, info = enhance(img, sigmas=DEFAULT_SIGMAS, gain=DEFAULT_GAIN, clip_pct=DEFAULT_CLIP)
    save(OUT_IMG / p["manual"], out); scores = M.evaluate_pair(ref, out, params)
    row = {"id": p["id"], "filename": p["manual"], "filename_ref": p["ref"],
           "label": p["label"], "width": img.shape[1], "height": img.shape[0],
           "sigmas": "/".join(str(int(x)) for x in info["sigmas"]),
           "gain": info["gain"], "clip_pct": info["clip_pct"], "variant": info["variant"]}
    row.update({k: round(info[k], 6) if math.isfinite(info[k]) else "" for k in
                ("mean_before", "mean_after", "std_after", "v_mean_before", "v_msr_mean",
                 "v_mean_after", "v_std_before", "v_std_after", "threshold_mean", "ratio_max", "clip_pct_out")})
    row.update({k: round(scores[k], 6) if math.isfinite(scores[k]) else "inf" for k in METRICS})
    row["ssim_rgb"] = round(scores["ssim_rgb"], 6)
    return row, scores


def run(pairs, limit=None, offset=0, shard=0, shards=1, suffix="", workers=1):
    if not 0 <= shard < shards: raise ValueError("shard harus pada rentang 0..shards-1")
    selected = pairs[shard::shards] if shards > 1 else pairs
    path = OUT / f"{CSV_NAME}{suffix}.csv"; done = _done(path)
    todo = [p for p in selected if p["manual"] not in done][offset:]
    if limit is not None: todo = todo[:limit]
    print(f"{len(done)} selesai, {len(todo)} akan diproses")
    if not todo: return
    OUT_IMG.mkdir(parents=True, exist_ok=True); params = M.load_niqe_params()
    new = not path.exists()
    with open(path, "a" if not new else "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        if new: writer.writeheader()
        started = time.time()
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
          for i, result in enumerate(pool.map(lambda p: _process_pair(p, params), todo), 1):
            if result is None: continue
            row, scores = result
            writer.writerow(row); fh.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} {row['filename']:26s} psnr={scores['psnr']:.2f} ssim={scores['ssim']:.3f} "
                      f"niqe={scores['niqe']:.2f} [{(time.time()-started)/i:.2f}s/citra]", flush=True)


def _read_rows():
    path = OUT / f"{CSV_NAME}.csv"
    if not path.exists(): return []
    with open(path, newline="", encoding="utf-8") as fh: rows = list(csv.DictReader(fh))
    for r in rows:
        for k in METRICS: r[k] = float(r[k])
    return rows


def summary():
    rows = _read_rows()
    if not rows: print("CSV belum ada atau kosong"); return
    labels = [x for x in ORDER if any(r["label"] == x for r in rows)]
    output = []
    for label in labels + ["SEMUA"]:
        sel = rows if label == "SEMUA" else [r for r in rows if r["label"] == label]
        rec = {"label": label, "n": len(sel)}
        for metric in METRICS:
            vals = np.array([r[metric] for r in sel]); vals = vals[np.isfinite(vals)]
            rec.update({f"{metric}_mean": round(float(vals.mean()), 6),
                        f"{metric}_median": round(float(np.median(vals)), 6),
                        f"{metric}_std": round(float(vals.std(ddof=1)), 6) if len(vals)>1 else 0.0})
        output.append(rec)
    target = OUT / f"ringkasan_{CSV_NAME}.csv"
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    print(f"ringkasan: {target}")
    _plot(output, labels); montage()


def _plot(records, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    all_data = {r["label"]: r for r in records}; fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, metric in zip(axes.ravel(), METRICS):
        values = [all_data[l][f"{metric}_mean"] for l in labels]
        stds = [all_data[l][f"{metric}_std"] for l in labels]
        ax.bar(labels, values, yerr=stds, capsize=3, color="#3f7f7f")
        ax.axhline(all_data["SEMUA"][f"{metric}_mean"], color="#b33", ls="--")
        ax.set_title(metric.upper()); ax.tick_params(axis="x", rotation=35, labelsize=8); ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"Metrik Retinex-DWT per kelas (UIEB, n={all_data['SEMUA']['n']})")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(OUT / f"grafik_{CSV_NAME}.png", dpi=150); plt.close(fig)


def montage():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picks = ["100_img_bluecast.png", "539_img_greencast.png", "101_img_hazy.png", "755_img_lowlight.png", "10139_img_mixed.png", "116_img_mild.png"]
    available = [p for p in picks if (MANUAL / p).exists() and (OUT_IMG / p).exists()]
    if not available: return
    fig, axes = plt.subplots(len(available), 3, figsize=(12, 3.3 * len(available)))
    for row, name in enumerate(available):
        rows = [r for r in build_pairs(False) if r["manual"] == name]
        if not rows: continue
        for ax, image, title in zip(axes[row], [load(MANUAL/name), load(OUT_IMG/name), load(REF/rows[0]["ref"])], ["Input", "Retinex-DWT", "Reference"]):
            ax.imshow(image); ax.set_title(f"{name}: {title}", fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "contoh_hasil_retinex_dwt.png", dpi=150); plt.close(fig)


def merge_shards(suffixes):
    seen, rows = set(), []
    for suffix in suffixes:
        path = OUT / f"{CSV_NAME}{suffix}.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["filename"] not in seen: seen.add(row["filename"]); rows.append(row)
    rows.sort(key=lambda r: r["filename"])
    if not rows: print("tidak ada shard"); return
    with open(OUT / f"{CSV_NAME}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HEADER); w.writeheader(); w.writerows(rows)
    print(f"gabung: {len(rows)} baris")


def dedupe():
    """Pertahankan satu baris per filename pada checkpoint yang sempat tumpang tindih."""
    path = OUT / f"{CSV_NAME}.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    unique = {}
    for row in rows:
        unique[row["filename"]] = row
    rows = [unique[name] for name in sorted(unique)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader(); writer.writerows(rows)
    print(f"deduplikasi: {len(unique)} unik dari {len(rows)} baris input")


def ablation(per_class=10):
    pairs = build_pairs(False); grouped = defaultdict(list)
    for pair in pairs: grouped[pair["label"]].append(pair)
    picks = [p for label in ORDER for p in grouped[label][::max(1, len(grouped[label])//per_class)][:per_class]]
    params, records = M.load_niqe_params(), []
    for p in picks:
        img, ref = load(MANUAL/p["manual"]), load(REF/p["ref"])
        for variant in ("intensity", "perchannel"):
            out, info = enhance(img, variant=variant); s = M.evaluate_pair(ref, out, params)
            records.append({"filename": p["manual"], "label": p["label"], "variant": variant,
                            "color_shift": round(info["color_shift"], 6), **{k: round(s[k], 6) for k in METRICS}, "ssim_rgb": round(s["ssim_rgb"], 6)})
    with open(OUT / "ablation_retinex_dwt.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    print(f"ablasi: {len(picks)} citra x 2 varian")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--summary", action="store_true"); ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--suffix", default="")
    ap.add_argument("--workers", type=int, default=1, help="jumlah worker thread evaluasi")
    ap.add_argument("--dedupe", action="store_true")
    ap.add_argument("--merge", nargs="*", default=None); args = ap.parse_args()
    if args.dedupe: dedupe()
    elif args.merge is not None: merge_shards(args.merge)
    elif args.summary: summary()
    elif args.ablation: ablation()
    else:
        pairs = build_pairs(); write_pairs(pairs); run(pairs, args.limit, args.offset, args.shard, args.shards, args.suffix, args.workers)


if __name__ == "__main__": main()
