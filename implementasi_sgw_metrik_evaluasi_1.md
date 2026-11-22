# Implementasi Standard Gray World + Evaluasi 9 Metrik (Catatan Langkah)

Dokumen ini mencatat **setiap langkah kerja** secara berurutan: apa yang diperiksa, apa yang
diputuskan, apa yang dijalankan, dan hasil apa yang keluar. Tujuannya transparansi — supaya
dosen/reviewer/tim bisa menelusuri asal setiap angka dan setiap file.

Ruang lingkup: implementasi **Standard Gray World (SGW)** manual (numpy saja) lalu evaluasi
9 metrik (4 full-reference + 5 no-reference) pada dataset UIEB yang sudah dilabeli.

---

## Log langkah

| # | Tanggal | Langkah | Hasil |
|---|---|---|---|
| 0 | 2026-11-22 | Inspeksi repo, dataset, dan environment | Lihat §1 |
| 1 | 2026-11-22 | Rencana implementasi + daftar keputusan | Lihat §2–§3 |
| 2 | — | *(menunggu keputusan NIQE & PCQI)* | — |

---

## 1. Hasil inspeksi awal (langkah 0)

### 1.1 State repo saat mulai

- `src/Metode/CLAHE.py` dan `src/Metode/SGW.py` **masih 0 byte** (placeholder kosong).
  Jadi belum ada konvensi kode tim yang bisa ditiru; struktur mengikuti screenshot tim
  (`src/metode/clahe_eval.py`, `dataset/hasil/metrik_clahe.csv`, `dataset/hasil/grafik_metrik_clahe.png`).
- Folder `src/Metode` memakai `M` kapital, dan sudah ada di repo — dipertahankan supaya konsisten
  di Windows maupun Linux.

### 1.2 Dataset

| Folder | Jumlah file | Keterangan |
|---|---|---|
| `Dataset/manual-890` | 886 | sudah berlabel: `bluecast` 175, `mixed` 196, `hazy` 164, `greencast` 130, `lowlight` 51, `mild` 170 |
| `Dataset/reference-890/reference-890` | 887 | nama masih asli (`100_img_.png`, `10139.png`, …) |
| `Dataset/raw-890` | 890 | citra degradasi asli UIEB |

- ID unik di `manual-890`: **880**, karena 6 ID punya 2 file dengan gambar berbeda:
  `4`, `557`, `758`, `837`, `841`, `890`.
- Pencocokan by-ID berhasil untuk 884 dari 886 file. **2 file butuh override eksplisit:**

| File manual | Reference yang benar | Dasar |
|---|---|---|
| `529_img_greencast.png` | `539.png` | file ini aslinya raw `539.png` yang di-rename saat perbaikan ID ganda (commit `958f162`) |
| `755_img_lowlight.png` | `756.png` | isi file identik dengan raw `756.png` (dicek md5) |

- Dimensi pasangan manual↔reference **identik** pada 7 sampel yang dicek (termasuk 2 kasus override),
  jadi tidak perlu resize saat menghitung metrik full-reference.

### 1.3 Environment

| Item | Nilai |
|---|---|
| Python | 3.14.2 (`C:\Users\Lenovo\AppData\Local\Programs\Python\Python314\python.exe`) |
| numpy | 2.5.0 |
| matplotlib | 3.11.0 |
| pillow | 12.2.0 |
| scipy | **tidak tersedia** → semua filter/konvolusi dibuat manual di numpy |

Catatan: `python` di PATH mengarah ke venv Hermes tanpa pip, jadi eksekusi skrip **harus**
memakai path Python314 di atas.

---

## 2. Rencana teknis (langkah 1)

### 2.1 Struktur file

```
src/Metode/SGW.py        algoritma Standard Gray World (numpy murni)
src/Metode/metrics.py    9 metrik, dipakai bersama SGW dan CLAHE
src/Metode/sgw_eval.py   runner: SGW -> simpan gambar -> metrik -> CSV + grafik
Dataset/hasil/
  sgw/<nama sama seperti manual>     hasil enhancement
  metrik_sgw.csv                     metrik per gambar
  ringkasan_metrik_sgw.csv           agregat per kelas + keseluruhan
  grafik_metrik_sgw.png              grid 3x3, satu subplot per metrik
```

### 2.2 Spesifikasi Standard Gray World

1. Baca citra → `float64` rentang [0,1], pisahkan kanal R, G, B.
2. `μR, μG, μB` = rata-rata tiap kanal; `μ = (μR + μG + μB) / 3`.
3. Gain per kanal `k_c = μ / max(μ_c, ε)` dengan ε = 1e-6.
4. `I'_c = clip(I_c · k_c, 0, 1)`.
5. Gain `k_r, k_g, k_b` dikembalikan dan disimpan ke CSV (kanal merah biasanya dapat gain
   paling besar; ini yang menjelaskan over-saturasi SGW pada citra underwater).

Tidak ada varian tambahan (tanpa rescale, tanpa deteksi piksel saturasi) karena yang diminta
adalah SGW standar.

### 2.3 Spesifikasi metrik

| Metrik | Jenis | Inti implementasi (semua manual, numpy) |
|---|---|---|
| MSE | FR | `mean((I−J)²)` skala 0–255 |
| PSNR | FR | `10·log10(255²/MSE)`; MSE = 0 → `inf` |
| SSIM | FR | Gaussian 11×11 σ=1.5, C1=(0.01·255)², C2=(0.03·255)², grayscale, konvolusi separable + padding reflect |
| PCQI | FR | patch 8×8 non-overlap; komponen mean, signal strength, structure |
| UIQM | NR | `0.0282·UICM + 0.2953·UISM + 3.5753·UIConM`; Lab manual, Sobel manual, log-AMEE |
| UCIQE | NR | `0.4680·σ_c + 0.2745·con_l + 0.2576·μ_s`; con_l = persentil 99−1 dari L |
| AG | NR | rumus sama dengan `src/labeling/features.py` (Xue 2024 Eq. 36) |
| IE | NR | entropi Shannon 256 bin dari grayscale |
| NIQE | NR | MSCN (Gaussian 7×7 σ=7/6) + AGGD 4 orientasi + patch 96×96 + Mahalanobis ke MVG |

### 2.4 Skema CSV

`metrik_sgw.csv`, satu baris per gambar:
`id, filename, filename_ref, label, width, height, gain_r, gain_g, gain_b, mse, psnr, ssim, pcqi, uiqm, uciqe, ag, ie, niqe`

### 2.5 Tahapan

| Fase | Isi | Checkpoint |
|---|---|---|
| 0 | Setup environment (tanpa install apa pun baru) | disetujui |
| 1 | `SGW.py` + uji 3 citra | hasil visual diperiksa |
| 2 | FR metrics + validasi numerik | laporan validasi |
| 3 | NR metrics (UIQM, UCIQE, AG, IE, NIQE) | laporan validasi |
| 4 | `sgw_eval.py` pada 25 citra contoh lintas kelas | CSV mini direview |
| 5 | Jalan penuh 886 citra + grafik + ringkasan | hasil akhir |

---

## 3. Keputusan yang menunggu (langkah 1)

| # | Hal | Status |
|---|---|---|
| 1 | NIQE: parameter resmi (`niqe_modelparameters.mat`) vs MVG di-fit dari 887 reference | **belum diputuskan** |
| 2 | PCQI: versi rumus (Wang et al. 2015 patch 8×8) | **belum diputuskan** |
| 3 | UCIQE μ_s: saturasi HSV (default) atau chroma Lab | default HSV |
| 4 | IE: entropi grayscale (default) atau rata-rata per kanal | default grayscale |
| 5 | Resolusi metrik: resolusi asli tanpa resize | default ya |
| 6 | Lokasi output: `Dataset/hasil/` + subfolder `sgw/` | default ya |
| 7 | Cakupan: 886 citra penuh atau sampel per kelas | default 886 |

---

## 4. Catatan kebersihan data (di luar lingkup, tapi ditemukan)

- `Dataset/manual-890` = 886 file, bukan 890. Tiga gambar dihapus tim di commit `c1611be`
  ("fix: hapus yang double"): `563_img_.png`, `567.png`, `598.png`; `567_img_lowlight.png` juga ikut hilang.
- `651.png` dihapus atas instruksi (gambar berbeda dari `651_img_bluecast.png`, bukan duplikat).
- Dua file penamaan menyimpang dari isi: `529_img_greencast.png` (isi = raw 539.png) dan
  `755_img_lowlight.png` (isi = raw 756.png). Dipakai tabel override di §1.2, bukan ditebak.
