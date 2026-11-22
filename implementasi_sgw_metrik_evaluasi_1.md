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
| 2 | 2026-11-22 | Keputusan disetujui (NIQE parameter resmi, PCQI Wang 2015, sisanya default) | §3 ditutup |
| 3 | 2026-11-22 | Fase 1: implementasi `src/Metode/SGW.py` + uji mandiri + uji 3 citra | Lihat §5 |
| 4 | 2026-11-22 | Fase 2–3: `metrics.py` (9 metrik) + parameter NIQE diekstrak dari `.mat` | Lihat §6 |
| 5 | 2026-11-22 | Fase 4: `sgw_eval.py`, pencocokan manual↔reference berbasis md5 | Lihat §7 |
| 6 | 2026-11-22 | Validasi silang vs scikit-image di venv terpisah; 3 bug diperbaiki | Lihat §8 |
| 7 | 2026-11-22 | Fase 5: jalan penuh 886 citra + ringkasan + grafik | Lihat §9 |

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

---

## 5. Fase 1 — Standard Gray World (`src/Metode/SGW.py`)

### 5.1 Isi modul

| Fungsi | Peran |
|---|---|
| `load(path)` | baca PNG → `float64` [0,1], RGB |
| `channel_means(img)` | μR, μG, μB |
| `gains_for(img)` | `k_c = μ / max(μ_c, ε)`, ε = 1e-6 |
| `enhance(img)` | terapkan gain + `clip` ke [0,1]; mengembalikan `(out, gains)` |
| `enhance_file(src, dst)` | baca → proses → simpan |
| `_self_test()` | uji sifat dasar, dijalankan lewat `python src/Metode/SGW.py` |

Seluruh operasi piksel di numpy. PIL hanya untuk baca/tulis berkas.

### 5.2 Uji mandiri (sintetis)

Citra uji dengan cast kebiruan (`mean = [0.125, 0.339, 0.447]`):

- gain `[2.429, 0.895, 0.680]`
- rata-rata kanal setelah SGW: `[0.3037, 0.3037, 0.3037]`, sebaran antar-kanal **0.000000**
- nilai tetap dalam [0, 1]

Artinya implementasi memenuhi definisi gray world: rata-rata ketiga kanal menjadi sama.

### 5.3 Uji pada 3 citra nyata (satu per kelas berbeda)

| File | mean R/G/B sebelum | gain R/G/B | mean sesudah | piksel ter-clip |
|---|---|---|---|---|
| `100_img_bluecast.png` | 0.090 / 0.529 / 0.688 | 4.848 / 0.823 / 0.633 | 0.429 / 0.435 / 0.435 | 1,46 % |
| `539_img_greencast.png` | 0.124 / 0.441 / 0.384 | 2.558 / 0.716 / 0.824 | 0.305 / 0.316 / 0.316 | 4,75 % |
| `10139_img_mixed.png` | 0.217 / 0.588 / 0.638 | 2.216 / 0.818 / 0.754 | 0.469 / 0.481 / 0.481 | 12,09 % |

Catatan penting: setelah clipping, rata-rata kanal merah sedikit di bawah kanal lain
(0.429 vs 0.435) karena sebagian piksel merah mentok di 255. Semakin besar `clip%`, semakin
kuat indikasi over-saturation — ini konsekuensi yang wajar dari SGW murni pada citra dengan
atenuasi merah ekstrem, dan akan dibahas apa adanya di paper, bukan ditutupi dengan rescale.

### 5.4 Verifikasi visual

Perbandingan sebelum/sesudah untuk 3 citra di atas sudah diperiksa secara visual (lihat
lampiran gambar pada percakapan terkait). Hasilnya: cast biru/hijau hilang dan warna objek
kembali netral, tetapi pada `10139_img_mixed.png` bagian yang semula gelap terlihat lebih
"pucat" karena clipping.

**Status fase 1: selesai, menunggu persetujuan untuk lanjut ke fase 2 (metrik full-reference).**

---

## 6. Fase 2–3 — Modul metrik (`src/Metode/metrics.py`)

### 6.1 Sumber rumus yang dipakai

| Metrik | Sumber acuan | Catatan penting |
|---|---|---|
| MSE / PSNR | definisi standar, skala 0–255 | MSE = 0 → PSNR = `inf` |
| SSIM | Wang et al. 2004 | Gaussian 11×11 σ=1.5, mode `valid`, grayscale |
| PCQI | kode MATLAB penulis (Wang et al. 2015, IEEE SPL 22(12)) | **bukan** patch 8×8: implementasi resmi memakai window Gaussian 11×11 σ=1.5, C=3, L=256 |
| UIQM | Panetta et al. 2016; implementasi rujukan `uiqm_utils.py` (FUnIE-GAN/Shallow-UWnet) | UICM (α-trimmed mean 10%, α=R−G, β=(R+G)/2−B), UISM (Sobel+EME 8×8), UIConM (log-AMEE 8×8) |
| UCIQE | Yang & Sowmya 2015 | σ_c = std chroma Lab, con_l = rata-rata 1% atas − 1% bawah luminance, μ_s = rata-rata chroma/L |
| AG | Xue et al. 2024 Eq. 36 | **skala [0,1]**, identik dengan `src/labeling/features.py` |
| IE | entropi Shannon | 256 bin grayscale, maksimum 8 bit |
| NIQE | Mittal et al. 2013; alur BasicSR/IQA-PyTorch | MSCN 7×7 σ=7/6, AGGD 4 orientasi, blok 96×96 dua skala, jarak Mahalanobis ke MVG pristine |

Parameter resmi NIQE: diunduh dari rilis IQA-PyTorch (`niqe_modelparameters.mat`, 8.347 byte),
lalu **diparse manual** (header + `miCOMPRESSED` + `zlib` + tag `miMATRIX`) tanpa scipy,
dan disimpan sebagai `src/Metode/niqe_params.npz` (7,3 KB) berisi
`mu_pris_param` (36,) dan `cov_pris_param` (36, 36) — sudah dicek simetris.

### 6.2 Keputusan implementasi yang menyimpang dari kebiasaan (dan alasannya)

1. **UISM memakai bobot 0.299 / 0.587 / 0.114.** Implementasi publik yang banyak disalin
   menulis `0.144` untuk kanal biru (salah ketik; total bobot jadi 1,03). Di sini dipakai
   nilai paper Panetta 2016 karena itu yang benar secara definisi.
2. **NIQE memakai kanal Y BT.601 rentang 16–235**, bukan grayscale 0–255, mengikuti
   implementasi rujukan. Ini mempengaruhi skala nilai NIQE secara absolut.
3. **Lab dihitung manual dengan white point D65.** Nilai acuan: putih → L=100, abu-abu 0,5 →
   L=53,39 (rumus D65; skimage versi lama memakai D50 sehingga sedikit berbeda ~0,2).

### 6.3 Dua bug yang ditemukan lewat pengujian (dan perbaikannya)

| Bug | Gejala | Perbaikan |
|---|---|---|
| Rumus `r_gam` NIQE salah transkripsi | NIQE mentok ~21–22 untuk **semua** citra, termasuk reference bersih | seharusnya Γ(2/α)² / (Γ(1/α)·Γ(3/α)); sebelumnya tertulis Γ(1/α)/Γ(3/α) |
| Konvolusi `valid` tidak separable | SSIM & PCQI 320 ms/citra | Gaussian 2D = produk luar dua Gaussian 1D, jadi dipakai dua konvolusi 1D `valid` → 79–83 ms/citra |

Kedua bug ketemu karena hasilnya diuji dulu, bukan langsung dipakai untuk 886 citra.

---

## 7. Fase 4 — Runner evaluasi (`src/Metode/sgw_eval.py`)

### 7.1 Cara mencocokkan manual ↔ reference

Penamaan manual sudah diberi label (`100_img_bluecast.png`), sedangkan reference masih
`100_img_.png`. Mencocokkan lewat nama saja **tidak cukup**: ada ID dengan dua gambar
berbeda (4, 557, 758, 837, 841, 890) dan dua file yang nama ID-nya sudah bergeser
(529 = isi raw 539.png, 755 = isi raw 756.png).

Karena itu pasangan dibentuk **berbasis md5**:

1. Hitung md5 setiap file `raw-890` → indeks `md5 → nama file raw`.
2. Untuk tiap file `manual-890`, cari md5-nya di indeks itu → dapat nama file raw.
3. Reference = file dengan nama yang sama di `reference-890` (karena UIEB memasangkan
   raw dan reference dengan nama identik).

Hasil: **886/886 pasangan terbentuk, semuanya lewat md5** (0 fallback, 0 tebakan).
Peta pasangan disimpan di `Dataset/hasil/pasangan_manual_reference.csv` supaya bisa diaudit
baris per baris.

### 7.2 Perilaku skrip

| Fitur | Keterangan |
|---|---|
| Antisantri | Baris CSV yang sudah ada dilewati, jadi skrip bisa dijalankan ulang setelah terputus |
| `--limit N` | uji cepat pada N citra pertama |
| `--offset N` | mulai dari citra ke-N |
| `--summary` | hitung agregat + gambar grafik dari CSV yang sudah ada |
| Output gambar | `Dataset/hasil/sgw/<nama file manual>.png` |
| CSV per citra | `Dataset/hasil/metrik_sgw.csv` |

Kolom CSV:
`id, filename, filename_ref, label, width, height, gain_r, gain_g, gain_b, gap_after, mse, psnr, ssim, ssim_rgb, pcqi, uiqm, uciqe, ag, ie, niqe`

`gap_after` = selisih rata-rata kanal maksimum–minimum **setelah** SGW. Nilainya kecil
(≈0,006) tetapi tidak pernah 0 karena clipping; ini bukti kuantitatif bahwa SGW mendekati
gray world tapi tidak persis, dan dipakai untuk membahas over-saturation.

---

## 8. Validasi silang implementasi (fase 3)

Dijalankan di **venv terpisah** (`scratch/valenv`, isinya numpy + scikit-image) yang hanya
dipakai untuk menguji, **tidak** dipakai oleh kode produksi. Tujuannya memastikan
implementasi manual tidak menyimpang dari pustaka rujukan.

| Metrik | Implementasi manual | scikit-image | Selisih |
|---|---|---|---|
| PSNR `100_img_bluecast` | 14,901 | 14,902 | 0,001 dB |
| PSNR `10139_img_mixed` | 13,930 | 13,927 | 0,003 dB |
| PSNR `906_img_greencast` | 16,098 | 16,098 | 0 |
| PSNR `101_img_hazy` | 19,891 | 19,891 | 0 |
| SSIM (luminance) 4 citra | 0,9337 / 0,8664 / 0,7251 / 0,9482 | sama persis | 0 |
| SSIM (rata-rata per kanal) | 0,7808 / 0,7361 / 0,7449 / 0,9493 | 0,7804 / 0,7356 / 0,7444 / 0,9486 | ≤ 0,0005 |
| UCIQE (Lab skimage, rumus sama) | 0,2774 / 0,2339 | 0,2774 / 0,2339 | 0 |
| NIQE astronot / coffee (foto natural) | 3,39 / 4,42 | — (tidak ada di skimage) | dalam rentang wajar 3–8 |
| NIQE + noise 0 / 1% / 3% / 8% | 3,39 / 3,79 / 5,11 / 7,82 | — | naik monoton (perilaku benar) |

### 8.1 Bug tambahan yang ketemu di fase ini

| Bug | Gejala | Perbaikan |
|---|---|---|
| MSCN memakai `(I − mu)/(mu + 1)` | NIQE semua citra ~15–21, **turun** saat noise ditambah (terbalik); fitur `beta` 80× lebih kecil dari model pristine | MSCN yang benar memakai simpangan baku lokal: `(I − mu)/(sigma + 1)` → NIQE astronaut 3,39 dan naik monoton terhadap noise |
| Blok NIQE tidak disamakan antar-skala | `ValueError` saat penggabungan fitur pada resolusi tertentu (8 blok vs 12 blok) | citra dipotong lebih dulu ke kelipatan 96 sehingga skala 2 (blok 48 pada citra setengah) menghasilkan jumlah blok sama |

Pelajaran yang dicatat: ketiga bug (r_gam, MSCN, blok) **tidak terlihat** dari angka mentah —
semuanya baru muncul ketika nilai dibandingkan dengan implementasi lain dan diuji
perilakunya (noise sweep). Ini alasan fase validasi dikerjakan sebelum jalan penuh.

### 8.2 Dua konvensi yang dilaporkan berdampingan

SSIM punya dua konvensi yang sama-sama lazim: luminance (definisi Wang 2004, cocok dengan
skimage `channel_axis=None`) dan rata-rata per kanal RGB (yang dipakai banyak paper UIE).
Selisihnya besar pada citra yang warna kanalnya berubah drastis (0,934 vs 0,781 pada satu
citra). Karena itu CSV memuat **keduanya** (`ssim` dan `ssim_rgb`) supaya perbandingan dengan
metode lain bisa memakai konvensi yang sama tanpa perlu menghitung ulang.




---

## 9. Fase 5 — Hasil evaluasi penuh (886 citra)

Dijalankan `python src/Metode/sgw_eval.py` → 886 baris, 886 berkas hasil, tanpa nilai kosong.
Distribusi kelas pada hasil **sama persis** dengan dataset: bluecast 175, mixed 196, hazy 164,
greencast 130, lowlight 51, mild 170.

### 9.1 Rata-rata metrik per kelas

| Kelas | n | MSE | PSNR (dB) | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greencast | 130 | 2046 | 16.005 | 0.800 | 0.744 | 0.621 | 5.287 | 0.314 | 0.023 | 6.707 | 4.831 |
| bluecast | 175 | 1526 | 17.062 | 0.900 | 0.812 | 0.776 | 5.056 | 0.441 | 0.033 | 7.255 | 5.112 |
| hazy | 164 | 1733 | 16.469 | 0.763 | 0.733 | 0.526 | 6.223 | 0.220 | 0.015 | 6.534 | 4.930 |
| lowlight | 51 | 2354 | 16.130 | 0.778 | 0.752 | 0.618 | 6.006 | 0.398 | 0.020 | 6.965 | 6.072 |
| mixed | 196 | 2539 | 15.270 | 0.786 | 0.726 | 0.687 | 6.213 | 0.341 | 0.023 | 6.611 | 6.069 |
| mild | 170 | 776 | 20.324 | 0.894 | 0.866 | 0.744 | 4.474 | 0.357 | 0.034 | 7.414 | 4.142 |
| **SEMUA** | **886** | **1768** | **16.973** | **0.827** | **0.775** | **0.672** | **5.505** | **0.341** | **0.025** | **6.912** | **5.118** |

Nilai adalah rata-rata; median tersedia di `ringkasan_metrik_sgw.csv`.
Arah metrik: MSE, NIQE lebih kecil lebih baik; PSNR, SSIM, PCQI, UIQM, UCIQE, AG, IE lebih besar lebih baik.

### 9.2 Temuan utama

1. **SGW paling cocok untuk `bluecast` dan `mild`.** SSIM tertinggi ada di sana (0,900 dan 0,894)
   dan NIQE terendah di `mild` (4,14). Alasannya sederhana: gain merah pada dua kelas ini
   paling dekat 1, sehingga kerusakan akibat pengali besar tidak terjadi.
2. **`mixed` paling buruk di metrik full-reference** (PSNR 15,27 dB, MSE 2539), sekaligus NIQE
   tertinggi bersama `lowlight` (6,07). Ini konsisten dengan hasil verifikasi visual: bagian
   gelap ber-cast ekstrem menjadi pink/salmon.
3. **`hazy` punya PCQI paling rendah (0,526) dan UCIQE paling rendah (0,220).** SGW hanya
   menyeimbangkan kanal, tidak menambah kontras, sehingga citra berkabut tetap pudar — malah
   cenderung makin keunguan seperti terlihat pada verifikasi visual.
4. **Metrik no-reference bisa menyesatkan bila dibaca sendiri.** `mixed` justru punya UIQM
   tinggi (6,21) padahal hasil visualnya terburuk. UIQM menghargai colorfulness, dan tint
   magenta hasil SGW menaikkan skor itu. Ini argumen kuat di paper bahwa UIQM tidak boleh
   dipakai tanpa metrik full-reference.

### 9.3 Ketidakstabilan SGW pada kanal merah yang hampir mati

| Statistik `gain_r` | Nilai |
|---|---|
| median | 1,48 |
| rata-rata | 4,23 |
| maksimum | **92,59** (`8046_img_mixed.png`) |
| citra dengan gain_r > 5 | 117 dari 886 |

Perbandingan PSNR:

| Kelompok | n | PSNR rata-rata |
|---|---|---|
| gain_r > 5 | 117 | **12,91 dB** |
| gain_r ≤ 5 | 769 | **17,59 dB** |

Jadi 13% citra dengan atenuasi merah ekstrem kehilangan ±4,7 dB PSNR dibanding sisanya.
Ini kelemahan bawaan gray world (bukan bug): saat rata-rata kanal merah mendekati nol, gain
menjadi sangat besar, piksel merah melonjak ke 255 dan clip. Kolom `gap_after` memperlihatkan
gejalanya (naik sampai 0,25 pada citra gain tinggi, dibanding ≈0,006 pada citra gain normal).

### 9.4 Berkas hasil

| Path | Isi |
|---|---|
| `Dataset/hasil/metrik_sgw.csv` | 886 baris, 20 kolom (per citra) |
| `Dataset/hasil/ringkasan_metrik_sgw.csv` | rata-rata, median, std per kelas + keseluruhan |
| `Dataset/hasil/grafik_metrik_sgw.png` | grid 3×3, satu panel per metrik (bar per kelas + error bar + garis rata-rata) |
| `Dataset/hasil/contoh_hasil_sgw.png` | perbandingan sebelum/sesudah untuk 6 citra (satu per kelas) |
| `Dataset/hasil/sgw/` | 886 citra hasil enhancement |
| `Dataset/hasil/pasangan_manual_reference.csv` | peta pasangan manual → raw → reference |

Cara menjalankan ulang dari root repo (memakai Python yang punya numpy + matplotlib):

```
python src/Metode/sgw_eval.py            # evaluasi (melanjutkan yang sudah ada)
python src/Metode/sgw_eval.py --summary  # ringkasan + grafik
python src/Metode/metrics.py             # uji mandiri metrik
python src/Metode/SGW.py                 # uji mandiri algoritma
```
