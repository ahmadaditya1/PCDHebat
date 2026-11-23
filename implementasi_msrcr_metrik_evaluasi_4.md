# Implementasi Multi-Scale Retinex with Color Restoration (MSRCR) + Evaluasi 9 Metrik (Catatan Langkah)

Dokumen ini mencatat **setiap langkah kerja** pengerjaan metode ketiga pada project ini:
apa yang diperiksa, apa yang diputuskan, apa yang dijalankan, dan hasil apa yang keluar.
Formatnya mengikuti catatan SGW (`implementasi_sgw_metrik_evaluasi_2.md`) dan CLAHE
(`dokumentasi_teknis_matematis_clahe_hsi_3.md`) supaya ketiga metode bisa dibaca berdampingan.

Ruang lingkup: implementasi **MSRCR** manual (numpy murni, PIL hanya untuk baca/tulis)
lalu evaluasi 9 metrik (4 full-reference + 5 no-reference) pada seluruh 886 citra dataset
UIEB yang sudah dilabeli.

| Metode | Status | Inti |
|---|---|---|
| SGW | selesai (dokumen `_2`) | koreksi color cast lewat keseimbangan rata-rata kanal |
| CLAHE (HSI) | selesai (dokumen `_3`) | peningkatan kontras lokal pada kanal Intensitas |
| **MSRCR** | **dokumen ini (`_4`)** | estimasi & pembuangan komponen iluminasi + color restoration |

### Penyimpangan dari plan (ringkas)

`plan_retinex.md` dieksekusi apa adanya pada formulasi matematis, parameter default, dan
pipeline evaluasi. Ada **dua hal yang sengaja menyimpang dari sketsa kode plan**, keduanya
diukur dan dijelaskan di §2.3 dan §5:

| # | Plan menuliskan | Yang dikerjakan | Alasan | Bukti |
|---|---|---|---|---|
| 1 | konvolusi separable dengan **loop eksplisit atas tap kernel** Gaussian | dua konvolusi 1D di **domain frekuensi (FFT)**, border reflect, kernel dipotong 3σ | untuk σ = 250 kernelnya 1501 tap → loop langsung butuh puluhan detik per citra | §2.3 — galat vs konvolusi langsung **1,2 × 10⁻¹⁵**; MSRCR jadi 1,4–2,8 s/citra |
| 2 | `β = 46` diperlakukan sebagai parameter penyetel ("konvensi log base-e", dan plan menanyakan perlu/tidaknya skema σ adaptif) | parameter Jobson dipertahankan, **ditambah temuan** bahwa `β`, `G`, `b`, dan basis log tidak berpengaruh pada output | tahap akhir pipeline (regangan persentil per kanal) menghapus semua transformasi affine per kanal | §5 — `β = 20 / 46 / 100` memberi hasil **identik** sampai 3 desimal |

Yang **tidak** berubah dari plan: formulasi SSR/MSR/CR/gain-offset/color balance, parameter
default `σ = {15, 80, 250}`, `α = 125`, `β = 46`, `G = 192`, `b = −30`, clip 1%, serta
seluruh alur evaluasi (md5 pairing, 9 metrik, checkpoint/resume, `--limit/--offset/--summary`).

---

## Log langkah

| # | Tanggal | Langkah | Hasil |
|---|---|---|---|
| 0 | 2026-11-23 | Baca `plan_retinex.md`, inspeksi repo, dataset, environment, ukuran citra | §1 |
| 1 | 2026-11-23 | Implementasi `src/Metode/MSRCR.py` (SSR → MSR → CR → gain-offset → color balance) + uji mandiri; konvolusi lewat FFT (**penyimpangan #1**, §2.3) | §2 |
| 2 | 2026-11-23 | Uji 3 citra (fase 1 plan) lalu perluas ke 6 citra, satu per kelas | §3 |
| 3 | 2026-11-23 | Implementasi `src/Metode/msrcr_eval.py` + smoke test 25 citra | §4 |
| 4 | 2026-11-23 | Analisis parameter: `β`/`G`/`b` tidak berpengaruh (**penyimpangan #2**, §5) | §5 |
| 5 | 2026-11-23 | Evaluasi penuh 886 citra (61 menit) + `--summary` (ringkasan, grafik, contoh visual) | §6 |
| 6 | 2026-11-23 | Perbandingan angka dengan SGW dan CLAHE (head-to-head per citra) | §7 |

---

## 1. Inspeksi awal (langkah 0)

### 1.1 State repo saat mulai

- `src/Metode/` sudah berisi `SGW.py`, `CLAHE.py`, `metrics.py`, `sgw_eval.py`,
  `clahe_eval.py`, dan `niqe_params.npz`. **Belum ada** modul MSRCR.
- Pola runner yang dipakai tim: satu skrip `<metode>_eval.py` per metode, CSV per citra +
  ringkasan per kelas + dua grafik (grid 3×3 metrik dan contoh visual per kelas).
  MSRCR mengikuti pola itu apa adanya, hanya beda modul algoritma dan kolom info.
- `metrics.py` sudah menyediakan `evaluate_pair(ref, out, niqe_model)` untuk 4 metrik FR +
  5 metrik NR, jadi fase metrik tidak dikerjakan ulang (lihat dokumen `_2` §6–§8 untuk
  detail rumus dan validasi silangnya).

### 1.2 Dataset (tidak berubah dari pengerjaan sebelumnya)

| Folder | Jumlah file | Keterangan |
|---|---|---|
| `Dataset/manual-890` | 886 | sudah berlabel: `bluecast` 175, `mixed` 196, `hazy` 164, `greencast` 130, `lowlight` 51, `mild` 170 |
| `Dataset/reference-890/reference-890` | 887 | nama masih asli (`100_img_.png`, `10139.png`, …) |
| `Dataset/raw-890` | 890 | citra degradasi asli UIEB |

Pasangan manual ↔ reference tetap dibentuk **berbasis md5** ke `raw-890` (bukan tebak nama),
dengan dua override eksplisit `529 → 539.png` dan `755 → 756.png`. Hasil pada run ini:
**886/886 pasangan terbentuk lewat md5, 0 fallback**.

### 1.3 Environment

| Item | Nilai |
|---|---|
| Python | 3.12.4 (`C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe`) |
| numpy | 2.1.3 |
| matplotlib | 3.10.3 |
| pillow | 11.2.1 |
| scipy / skimage | **tidak tersedia** → semua konvolusi, statistik, dan metrik dibuat manual di numpy |

### 1.4 Ukuran citra (menentukan biaya komputasi MSRCR)

| Ukuran (W×H) | n | Ukuran (W×H) | n |
|---|---|---|---|
| 640×480 | 163 | 828×415 | 13 |
| 1280×720 | 102 | 275×183 | 13 |
| 500×375 | 62 | 640×360 | 12 |
| 500×333 | 39 | 828×621 | 12 |
| 1800×1295 | 23 | terkecil: 276×182 | 1 |
| 1800×1350 | 16 | terbesar: 2180×1447 | 1 |

Konsekuensi penting: skala terbesar yang diminta plan (σ = 250) berarti kernel Gaussian
selebar **1501 piksel** — lebih lebar dari separuh citra terkecil dan sebanding dengan citra
terbesar. Ini yang memaksa keputusan implementasi konvolusi di §2.3.

---

## 2. Fase 1 — Modul algoritma (`src/Metode/MSRCR.py`)

### 2.1 Isi modul

| Fungsi | Peran |
|---|---|
| `load(path)` | baca PNG → `float64` [0,1], RGB |
| `save(path, img)` | simpan `float64` [0,1] → PNG 8-bit |
| `_next_fast_len(n)` | panjang FFT efisien (bilangan 5-smooth terkecil ≥ n) |
| `gaussian_blur(img, sigma)` | Gaussian 2D separable (border reflect) lewat FFT, 2D atau 3D |
| `single_scale_retinex(channel, sigma)` | SSR satu kanal (dipakai untuk dokumentasi/uji) |
| `multi_scale_retinex(img255, sigmas, weights)` | MSR seluruh kanal sekaligus |
| `color_restoration(img255, alpha, beta)` | faktor Color Restoration `C_c` |
| `simplest_color_balance(img, low_pct, high_pct)` | potong ekor persentil + regang linear ke [0,1] |
| `enhance(img, …)` | pipeline penuh, mengembalikan `(out, info)` |
| `enhance_file(src, dst, …)` | baca → proses → simpan |
| `_self_test()` | uji sifat dasar, dijalankan lewat `python src/Metode/MSRCR.py` |

Seluruh operasi piksel di numpy. PIL hanya untuk baca/tulis berkas, sama seperti `SGW.py`
dan `CLAHE.py`.

### 2.2 Formulasi matematis

**Tahap 1 — Skala kerja.** Citra masuk `float64` [0,1] lalu diskalakan ke 0–255,
`I_c(x,y) = 255 · I_c^norm(x,y)`, dan ditambah offset kecil `ε = 1` agar `log(0)` tidak terjadi.

**Tahap 2 — Single-Scale Retinex (SSR).** Untuk tiap kanal `c ∈ {R,G,B}` dan skala σ:

$$R^{\sigma}_{\mathrm{SSR},c}(x,y) = \ln\!\big(I_c(x,y) + \varepsilon\big) - \ln\!\big((G_\sigma * I_c)(x,y) + \varepsilon\big)$$

dengan `G_σ` kernel Gaussian 2D ternormalisasi:

$$G_\sigma(i,j) = \frac{1}{2\pi\sigma^2}\exp\!\left(-\frac{i^2+j^2}{2\sigma^2}\right),\qquad |i|,|j| \le \lceil 3\sigma \rceil$$

Suku pertama adalah citra itu sendiri (yang mengandung iluminasi × reflektansi), suku kedua
adalah estimasi iluminasi hasil blur. Selisih log keduanya = estimasi **reflektansi**.

**Tahap 3 — Multi-Scale Retinex (MSR).** Gabungan beberapa skala dengan bobot `w_n`:

$$R_{\mathrm{MSR},c}(x,y) = \sum_{n=1}^{N} w_n \cdot R^{\sigma_n}_{\mathrm{SSR},c}(x,y), \qquad w_n = \frac{1}{N}$$

Default `N = 3`, `σ = {15, 80, 250}` (detail halus → tonal range lebar), bobot merata 1/3.

**Tahap 4 — Color Restoration (CR).** MSR murni cenderung pudar/abu-abu karena iluminasi
dibuang. Komponen CR mengembalikan proporsi warna tiap kanal:

$$C_c(x,y) = \beta \cdot \ln\!\left(\alpha \cdot \frac{I_c(x,y) + \varepsilon}{\sum_{j \in \{R,G,B\}} I_j(x,y) + 3\varepsilon}\right)$$

Default Jobson et al. (1997): `α = 125`, `β = 46`.

**Tahap 5 — MSRCR dan normalisasi gain-offset.**

$$\mathrm{MSRCR}_c(x,y) = C_c(x,y)\cdot R_{\mathrm{MSR},c}(x,y)$$
$$\tilde{O}_c(x,y) = G \cdot \mathrm{MSRCR}_c(x,y) + b$$

Default `G = 192`, `b = −30`.

**Tahap 6 — Simplest color balance.** Per kanal, potong `p%` nilai terbawah dan `p%` nilai
teratas, lalu regang linear sisa rentang ke [0,1]:

$$O_c(x,y) = \operatorname{clip}\!\left(\frac{\tilde{O}_c(x,y) - \tilde{O}_c^{(p)}}{\tilde{O}_c^{(100-p)} - \tilde{O}_c^{(p)}},\, 0,\, 1\right)$$

dengan `Õ^(p)` persentil ke-`p` kanal tersebut. Default `p = 1%`. Kalau rentang tidak
terdefinisi (kanal nyaris konstan), kanal diisi 0,5.

### 2.3 Penyimpangan #1 — konvolusi Gaussian lewat FFT (bukan loop tap kernel)

Plan semula menuliskan konvolusi separable dengan loop eksplisit atas tap kernel. Untuk
σ = 250 itu berarti 1501 tap × 2 arah × 3 kanal per citra — pada citra 2180×1447 biayanya
kira-kira 4,9 × 10⁹ perkalian-tambah per kanal dan berjalan **puluhan detik per citra**.
Karena itu implementasinya memakai dua konvolusi 1D di **domain frekuensi**:

1. Kernel 1D `g` (panjang `2r+1`, `r = ⌈3σ⌉`) dinormalisasi.
2. Citra di-`pad` `reflect` selebar `r` di kiri-kanan, lalu `rfft` dengan panjang
   `n = next_fast_len(W + 4r)` sehingga konvolusi **linear** (tanpa aliasing) dan hasilnya
   diambil pada irisan `[2r, 2r+W)`.
3. Langkah yang sama diulang untuk arah kolom.

Biaya menjadi `O(H·W log(H·W))` dan **tidak bergantung pada σ**.

Validasi: pada citra uji 24×30, σ = 3, hasil FFT dibandingkan dengan konvolusi 2D langsung
(double loop atas seluruh tap kernel) menghasilkan **galat absolut maksimum 1,2 × 10⁻¹⁵**
(batas presisi mesin). Fungsi ini juga diuji pada citra 182×276 dengan σ = 250, yaitu kasus
di mana lebar padding (750) jauh melebihi ukuran citra — tetap benar dan tidak error.

### 2.4 Uji mandiri (`python src/Metode/MSRCR.py`)

| Uji | Kriteria | Hasil |
|---|---|---|
| Konvolusi FFT vs langsung | galat < 1e-9 | **1,22e-15** |
| Bentuk & rentang output | sama dengan input, ∈ [0,1] | lolos |
| Kontras naik pada citra kebiruan sintetis | std sesudah > sebelum | **0,1745 → 0,2676** |
| Citra konstan 0,8 → seragam (tidak meledak) | std < 1e-6 | lolos (MSR ≡ 0 untuk citra konstan) |

Uji terakhir penting: untuk citra seragam, `G_σ * I = I` sehingga `R_MSR ≡ 0` dan hasilnya
tidak bergantung amplitudo — perilaku yang benar secara teori.

### 2.5 Uji pada 6 citra nyata (fase 1 plan)

Satu citra per kelas; waktu proses (pengukuran awal) dan perubahan statistik:

| File | Kelas | Ukuran | Waktu | mean sebelum → sesudah | std sesudah |
|---|---|---|---|---|---|
| `100_img_bluecast.png` | bluecast | 800×450 | 1,29 s | 0,435 → 0,519 | 0,241 |
| `539_img_greencast.png` | greencast | 500×333 | 0,53 s | 0,316 → 0,554 | 0,231 |
| `101_img_hazy.png` | hazy | 550×363 | 0,76 s | 0,484 → 0,688 | 0,217 |
| `755_img_lowlight.png` | lowlight | 1280×720 | 2,18 s | 0,304 → 0,587 | 0,225 |
| `10139_img_mixed.png` | mixed | 640×360 | 0,82 s | 0,481 → 0,683 | 0,228 |
| `116_img_mild.png` | mild | 1024×709 | 1,92 s | 0,456 → 0,568 | 0,218 |

Waktu murni algoritma **0,5–2,4 s/citra** tergantung ukuran (rata-rata ±1,2 s).

---

## 3. Verifikasi visual (fase 1)

Dibandingkan berdampingan dengan input, hasil CLAHE yang sudah ada, dan reference:

| Kelas | Karakter hasil MSRCR |
|---|---|
| bluecast | cast biru hilang paling tuntas di antara tiga metode; warna karang hijau/coklat muncul kembali |
| greencast | cast hijau netral, karang kembali kemerahan (paling dekat ke reference) |
| mixed | bagian gelap ikut terangkat (tidak lagi pink seperti pada SGW), warna cangkang kembali coklat |
| lowlight | paling menonjol: area gelap terangkat kuat, tetapi muncul **halo** di sekitar objek berkontras tinggi (ciri khas Retinex) |
| hazy | cast hilang, tetapi **pada sampel ini** hasilnya pucat; secara agregat kelas `hazy` justru menjadi kasus terbaik MSRCR (lihat §6.2 poin 1) |
| mild | warna paling natural, mendekati reference |

Metrik keenam citra uji (dari CSV run penuh):

| File | PSNR (dB) | SSIM | PCQI | UIQM | NIQE |
|---|---|---|---|---|---|
| `100_img_bluecast.png` | 15.18 | 0.831 | 1.006 | 2.68 | 4.83 |
| `539_img_greencast.png` | 11.91 | 0.602 | 0.751 | 2.84 | 5.19 |
| `101_img_hazy.png` | 14.54 | 0.840 | 1.007 | 2.77 | 3.77 |
| `755_img_lowlight.png` | 9.97 | 0.633 | 0.877 | 2.91 | 5.18 |
| `10139_img_mixed.png` | 14.67 | 0.897 | 0.743 | 3.00 | 4.33 |
| `116_img_mild.png` | 17.45 | 0.890 | 1.029 | 2.92 | 3.52 |

Kesimpulan fase 1: implementasi berjalan benar dan sesuai karakter MSRCR klasik —
keunggulan di koreksi cast & pengangkatan bayangan, kelemahan di citra berkabut/flat
dan artefak halo. Sampel `539_img_greencast` dan `755_img_lowlight` di atas berada di ekor
bawah distribusi (PSNR < 12 dB); penyebabnya dibahas di §9.

---

## 4. Fase 2 — Runner evaluasi (`src/Metode/msrcr_eval.py`)

### 4.1 Perbedaan dengan `clahe_eval.py`

| Hal | CLAHE | MSRCR |
|---|---|---|
| Modul algoritma | `from CLAHE import enhance` | `from MSRCR import enhance` |
| Kolom info | `i_mean_before, i_mean_after, i_std_after` | `mean_before, mean_after, std_after` |
| Folder output | `Dataset/hasil/CLAHE/` | `Dataset/hasil/MSRCR/` |
| CSV | `metrik_clahe.csv` | `metrik_msrcr.csv` |
| Ringkasan | `ringkasan_metrik_clahe.csv` | `ringkasan_metrik_msrcr.csv` |
| Grafik | `grafik_metrik_clahe.png`, `contoh_hasil_clahe.png` | `grafik_metrik_msrcr.png`, `contoh_hasil_msrcr.png` |
| CLI tambahan | `--grid`, `--clip-limit` | `--sigmas`, `--alpha`, `--beta`, `--gain`, `--offset-val`, `--low-pct`, `--high-pct` |

Yang **sama persis** (dipakai ulang, bukan ditulis ulang): pencocokan md5
`build_pairs()`, mekanisme checkpoint/resume (baris yang sudah ada dilewati),
`--limit` / `--offset` / `--summary`, dan struktur grafik 3×3 + contoh visual per kelas.

Catatan penamaan: opsi CLI `--offset` sudah dipakai untuk "mulai dari citra ke-N", jadi
offset gain-offset MSRCR memakai nama `--offset-val`.

### 4.2 Header CSV

```
id, filename, filename_ref, label, width, height,
mean_before, mean_after, std_after,
mse, psnr, ssim, ssim_rgb, pcqi, uiqm, uciqe, ag, ie, niqe
```

`ssim` dan `ssim_rgb` sama-sama ada mengikuti keputusan dokumen `_2` §8.2 (dua konvensi
SSIM dilaporkan berdampingan supaya bisa dibandingkan dengan paper mana pun).

### 4.3 Smoke test 25 citra

`python src/Metode/msrcr_eval.py --limit 25`:

- 25 baris CSV + 25 berkas di `Dataset/hasil/MSRCR/`, **0 nilai kosong**, 19 kolom terbaca.
- Contoh baris pertama (`100_img_bluecast.png`): PSNR 15,18 dB · SSIM 0,831 ·
  SSIM-RGB 0,776 · PCQI 1,006 · UIQM 2,681 · UCIQE 0,454 · NIQE 4,83.
- Laju awal 2,3–4,0 s/citra (naik seiring ukuran citra), sesuai perkiraan plan 3–5 s/citra.
- Nilai sudah wajar menurut kriteria sanity check plan (PSNR 12–25 dB, SSIM > 0,5,
  NIQE < 10), jadi lanjut ke jalan penuh.

---

## 5. Penyimpangan #2 — parameter `β`, `G`, `b` ternyata tidak berpengaruh (dan mengapa itu bukan bug)

Plan menyebut `β = 46` sebagai "konvensi log base-e", padahal 46 berasal dari konvensi
log₁₀ — lalu menanyakan apakah parameter ini cukup atau perlu skema tambahan. Saat diuji,
pertanyaan itu berubah bentuk: kalau basis log dan `β` diganti, apakah hasil berubah?

Jawabannya **tidak**, dan alasannya bukan kebetulan. Tahap terakhir pipeline adalah
regangan persentil **per kanal**. Setiap transformasi affine per kanal
(`a·x + b`, `a > 0`) hilang oleh regangan itu (persentil ikut terskala/tergeser, hasil
normalisasi sama). Akibatnya:

| Parameter | Berpengaruh? | Sebab |
|---|---|---|
| `β` (color restoration) | **tidak** | hanya mengalikan seluruh medan MSRCR dengan skalar → affine |
| `G` (gain) | **tidak** | hanya mengalikan → affine |
| `b` (offset) | **hampir tidak** | hanya menambah konstanta; baru terasa kalau `\|b\|` sebanding dengan rentang medan |
| basis log (e vs 10) | **tidak** | konstanta 2,303 pada suku log = pengali konstan pada `C_c` |
| `α` | **ya, tetapi kecil** | `ln α` masuk **di dalam** `C_c` lalu dikalikan `R_MSR` per kanal, jadi mengubah bentuk medan, bukan skalanya |
| `σ` (skala) & bobot | **ya** | menentukan estimasi iluminasi |
| `p` (persentase clip) | **ya** | menentukan titik potong regangan |

Bukti numerik (dua citra uji, nilai dibulatkan 3 desimal):

| Varian | `101_img_hazy` mean/std/sat/PSNR/SSIM/NIQE | `755_img_lowlight` mean/std/sat/PSNR/SSIM/NIQE |
|---|---|---|
| default (`β = 46`) | 0,688 / 0,217 / 0,113 / 12,37 / 0,784 / 3,77 | 0,587 / 0,225 / 0,296 / 8,52 / 0,603 / 5,18 |
| `β = 20` | **identik** | **identik** |
| `β = 100` | **identik** | **identik** |
| clip 3% | 0,665 / 0,262 / 0,136 / 12,38 / 0,718 / 3,55 | 0,583 / 0,269 / 0,342 / 8,49 / 0,577 / 4,95 |

Implikasi untuk paper: parameter default Jobson et al. dipertahankan **karena itu nilai
acuan literatur**, bukan karena hasilnya bergantung padanya. Yang benar-benar menentukan
karakter hasil adalah himpunan skala `σ` dan persentase clip. Kriteria pemilihan `p = 1%`
mengikuti konvensi *simplest color balance* (1% ekor tiap sisi); menaikkan ke 3% menaikkan
kontras (std) tetapi menurunkan SSIM, jadi nilai default dipertahankan.

Efek `α` juga diukur (`101_img_hazy.png`): `α = 25 / 125 / 500` memberi mean
0,6809 / 0,6877 / 0,6897 dan PSNR 12,69 / 12,37 / 12,28 dB — arahnya konsisten tetapi
magnitudonya kecil, sehingga `α = 125` (default Jobson) tidak akan mengubah kesimpulan.

---

## 6. Fase 3–5 — Hasil evaluasi penuh (886 citra)

Dijalankan `python src/Metode/msrcr_eval.py` (melanjutkan 25 citra smoke test) lalu
`python src/Metode/msrcr_eval.py --summary`. Hasil: **886 baris CSV, 886 berkas PNG,
tanpa nilai kosong**. Distribusi kelas pada hasil sama persis dengan dataset: bluecast 175,
mixed 196, hazy 164, greencast 130, lowlight 51, mild 170.

Statistik bantu dari kolom info: `mean_before` rata-rata **0,419** dan `mean_after`
**0,552** (MSRCR menaikkan kecerahan rata-rata ±13 poin persen), `std_after` rata-rata
**0,213** (rentang 0,132–0,339).

Sebaran kualitas per citra: PSNR kuartil 25/50/75 = **12,57 / 14,60 / 17,27 dB**
(168 citra < 12 dB, 82 citra > 20 dB); SSIM < 0,5 pada 12 citra; NIQE > 8 pada 32 citra.
Artinya kriteria *sanity check* plan (PSNR 12–25 dB, SSIM > 0,5, NIQE < 10) terpenuhi untuk
mayoritas besar citra, dengan ekor distribusi yang dibahas di §9.

### 6.1 Rata-rata metrik per kelas

| Kelas | n | MSE | PSNR (dB) | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greencast | 130 | 2008 | 15.89 | 0.815 | 0.777 | 0.900 | 2.96 | 0.436 | 0.045 | 7.5 | 4.53 |
| bluecast | 175 | 3884 | 12.90 | 0.741 | 0.725 | 0.720 | 3.02 | 0.408 | 0.045 | 7.2 | 4.89 |
| hazy | 164 | 1501 | **17.88** | **0.882** | **0.842** | **0.956** | 3.05 | 0.427 | 0.040 | 7.4 | **4.08** |
| lowlight | 51 | 3797 | 13.01 | 0.761 | 0.736 | 0.819 | 2.89 | 0.402 | 0.038 | 7.5 | 4.93 |
| mixed | 196 | 2433 | 15.13 | 0.750 | 0.722 | 0.844 | 3.01 | 0.445 | 0.036 | 7.3 | 5.00 |
| mild | 170 | 3148 | 14.29 | 0.820 | 0.793 | 0.811 | 2.92 | 0.385 | 0.049 | 7.3 | 4.00 |
| **SEMUA** | **886** | **2700** | **15.03** | **0.796** | **0.767** | **0.841** | **2.99** | **0.419** | **0.042** | **7.3** | **4.54** |

Nilai adalah rata-rata; median dan std tersedia di `ringkasan_metrik_msrcr.csv`.
Arah metrik: MSE, NIQE lebih kecil lebih baik; PSNR, SSIM, PCQI, UIQM, UCIQE, AG, IE lebih
besar lebih baik.

Catatan pembacaan: urutan kelas pada kolom MSE bisa berbeda dari kolom PSNR karena PSNR
adalah transformasi non-linear (`10·log10(255²/MSE)`). Rata-rata MSE menimbang citra dengan
galat besar, sedangkan rata-rata PSNR menimbang tiap citra dalam skala dB. Keduanya benar
sebagai rata-rata besaran yang berbeda, bukan saling bertentangan; median ada di CSV untuk
pembacaan yang lebih tahan outlier.

### 6.2 Temuan utama

1. **Kelas `hazy` adalah kasus terbaik MSRCR** dan satu-satunya tempat ia mengungguli kedua
   metode lain pada sekaligus PSNR (17,88 dB), SSIM (0,882), PCQI (0,956), dan NIQE (4,08);
   hanya MSE yang sedikit di atas CLAHE (1501 vs 1323) karena rata-rata MSE ditarik beberapa
   citra bergalat besar. Masuk akal: pada citra berkabut, reference juga merupakan hasil
   penghilangan kabut, sehingga "normalisasi iluminasi" ala Retinex sejalan dengan target,
   dan MSRCR menambah kontras yang hilang tanpa merusak struktur.
2. **Kelas `bluecast` dan `lowlight` adalah kasus terburuk** (PSNR 12,90 dan 13,01 dB, MSE
   tertinggi 3884/3797). Penyebabnya bukan bug, melainkan definisi MSRCR: ia membuang
   komponen iluminasi, sementara ground truth UIEB pada dua kelas ini **masih**
   mempertahankan cast atmosfer biru/remang. Semakin "bersih" hasil MSRCR, semakin jauh
   jaraknya dari reference pada metrik full-reference (MSE/PSNR).
3. **Semua kelas menjadi lebih netral warnanya.** UCIQE hampir rata antar kelas
   (0,385–0,445, rentang hanya 0,06) dibanding SGW (0,220–0,441) dan CLAHE (0,334–0,507).
   Ini bukti kuantitatif bahwa MSRCR paling konsisten menyeragamkan kualitas warna.
4. **UIQM MSRCR paling rendah dari ketiga metode (2,99 vs SGW 5,50 dan CLAHE 3,75).**
   UIQM menghargai *colorfulness*; tint magenta hasil SGW justru menaikkan skornya.
   Sebaliknya MSRCR menghasilkan warna paling netral sehingga "dihukum" UIQM. Ini
   memperkuat argumen dokumen `_2` §9.2.4: metrik no-reference tidak boleh dibaca sendiri.
5. **NIQE (naturalness) MSRCR 4,54** — mengalahkan SGW (5,12) pada **717 dari 886** citra
   (81%), tetapi masih di bawah CLAHE (4,29); MSRCR lebih baik dari CLAHE hanya pada 386
   dari 886 citra. Konsisten dengan karakter visual: MSRCR menghilangkan cast (SGW gagal),
   tetapi menyisakan halo dan amplifikasi noise (CLAHE tidak).
6. **Kontras lokal (AG 0,042) setara CLAHE (0,044)** dan jauh di atas SGW (0,025), tetapi
   PCQI 0,841 masih di bawah CLAHE 0,976. MSRCR menambah *global* contrast (IE 7,3 ≈ CLAHE
   7,4) tetapi tidak menambah kontras *lokal* sebanyak CLAHE.

### 6.3 Waktu proses

| Tahap | 800×450 | 1280×720 | 1024×709 |
|---|---|---|---|
| MSRCR (algoritma) | 1,39 s | 2,68 s | 2,84 s |
| 9 metrik (`metrics.py`) | 2,18 s | 5,17 s | 4,98 s |
| **total per citra** | **3,57 s** | **7,85 s** | **7,82 s** |

Run penuh 886 citra selesai dalam **±61 menit** (rata-rata 4,26 s/citra, 14.52→15.53).
Catatan: yang dominan bukan MSRCR-nya, melainkan perhitungan 9 metrik. Perkiraan plan
(3–5 s/citra untuk MSRCR saja) ternyata **terlalu pesimistis** — berkat konvolusi FFT,
algoritma MSRCR sendiri hanya 1,4–2,8 s/citra.

---

## 7. Perbandingan dengan SGW dan CLAHE

### 7.1 Rata-rata seluruh 886 citra

| Metode | MSE | PSNR (dB) | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---|---|---|---|---|---|---|---|---|---|
| SGW | **1768** | **16.97** | 0.827 | **0.775** | 0.672 | **5.50** | 0.341 | 0.025 | 6.9 | 5.12 |
| CLAHE | 1815 | 16.68 | **0.880** | **0.793** | **0.976** | 3.75 | **0.431** | **0.044** | **7.4** | **4.29** |
| MSRCR | 2700 | 15.03 | 0.796 | 0.767 | 0.841 | 2.99 | 0.419 | 0.042 | 7.3 | 4.54 |

### 7.2 PSNR / SSIM / NIQE per kelas

| Kelas | PSNR SGW | PSNR CLAHE | PSNR MSRCR | SSIM SGW | SSIM CLAHE | SSIM MSRCR | NIQE SGW | NIQE CLAHE | NIQE MSRCR |
|---|---|---|---|---|---|---|---|---|---|
| greencast | 16.01 | 14.66 | 15.89 | 0.80 | **0.87** | 0.81 | 4.83 | **4.11** | 4.53 |
| bluecast | 17.06 | **17.20** | 12.90 | **0.90** | 0.89 | 0.74 | 5.11 | **4.52** | 4.89 |
| hazy | 16.47 | 17.50 | **17.88** | 0.76 | 0.88 | **0.88** | 4.93 | 4.10 | **4.08** |
| lowlight | 16.13 | **18.03** | 13.01 | 0.78 | **0.88** | 0.76 | 6.07 | **4.96** | 4.93 |
| mixed | **15.27** | 15.14 | 15.13 | 0.79 | **0.89** | 0.75 | 6.07 | **4.51** | 5.00 |
| mild | **20.32** | 18.29 | 14.29 | **0.89** | 0.86 | 0.82 | 4.14 | **3.93** | 4.00 |
| **SEMUA** | **16.97** | 16.68 | 15.03 | 0.83 | **0.88** | 0.80 | 5.12 | **4.29** | 4.54 |

### 7.3 Kemenangan head-to-head (886 citra pasangan yang sama)

| Perbandingan | Hasil |
|---|---|
| PSNR MSRCR > CLAHE | 381 / 886 (43%) |
| SSIM MSRCR > CLAHE | 267 / 886 (30%) |
| NIQE MSRCR < CLAHE | 386 / 886 (44%) |
| PSNR MSRCR > SGW | 335 / 886 (38%) |
| SSIM MSRCR > SGW | 340 / 886 (38%) |
| NIQE MSRCR < SGW | **717 / 886 (81%)** |

### 7.4 Cara membaca hasil ini untuk paper

- **MSRCR bukan pengganti, tapi pelengkap.** Ia menang pada `hazy` (PSNR/SSIM/NIQE) dan
  pada *kualitas warna* (UCIQE yang stabil antar kelas, NIQE jauh lebih baik dari SGW untuk
  81% citra), tetapi kalah dari CLAHE pada metrik yang menghargai struktur & kontras lokal
  (SSIM, PCQI, AG).
- **Kombinasi paling logis** untuk diusulkan sebagai arah lanjutan: MSRCR (koreksi cast dan
  iluminasi) → CLAHE (kontras lokal) → SGW hanya sebagai pembanding sederhana. Untuk paper
  perbandingan, ketiganya sudah cukup untuk menunjukkan trade-off
  *cast vs kontras vs artefak*.
- **Angka UIQM dan AG tidak boleh dibaca sebagai "kualitas"** tanpa mendampingi PSNR/SSIM:
  SGW unggul UIQM justru karena tint magenta, bukan karena hasil terlihat lebih baik.

---

## 8. Berkas hasil & cara menjalankan ulang

| Path | Isi |
|---|---|
| `Dataset/hasil/metrik_msrcr.csv` | 886 baris, 19 kolom (metrik per citra) |
| `Dataset/hasil/ringkasan_metrik_msrcr.csv` | rata-rata, median, std per kelas + keseluruhan |
| `Dataset/hasil/grafik_metrik_msrcr.png` | grid 3×3, satu panel per metrik (bar per kelas + error bar + garis rata-rata) |
| `Dataset/hasil/contoh_hasil_msrcr.png` | perbandingan Input \| MSRCR \| Reference untuk 6 citra (1 per kelas) |
| `Dataset/hasil/MSRCR/` | 886 citra hasil enhancement (nama sama seperti `manual-890`) |
| `Dataset/hasil/pasangan_manual_reference.csv` | peta pasangan manual → raw → reference |

Kode:

| Path | Isi |
|---|---|
| `src/Metode/MSRCR.py` | algoritma MSRCR (numpy murni) |
| `src/Metode/msrcr_eval.py` | runner evaluasi (pakai ulang `metrics.py`) |

Cara menjalankan ulang dari root repo:

```
python src/Metode/MSRCR.py            # uji mandiri algoritma
python src/Metode/msrcr_eval.py       # evaluasi (melanjutkan yang sudah ada)
python src/Metode/msrcr_eval.py --summary   # ringkasan + grafik + contoh visual
```

Contoh penyetelan parameter lewat CLI:

```
python src/Metode/msrcr_eval.py --sigmas 15 80 250 --alpha 125 --low-pct 1 --high-pct 1
```

---

## 9. Keterbatasan yang dilaporkan apa adanya

Semua temuan di bawah berasal dari pemeriksaan visual citra hasil, bukan asumsi:

1. **Halo di sekitar objek berkontras tinggi.** Terlihat jelas pada
   `755_img_lowlight.png` (ikan badut) dan `4070_img_lowlight.png` (hiu). Ini konsekuensi
   pembuangan iluminasi: gradien tajam pada estimasi blur menghasilkan "pendar" terang.
   Ciri khas Retinex, bukan bug implementasi.
2. **Amplifikasi noise dan artefak kompresi JPEG.** Pada citra dengan area gelap-seragam
   dan kompresi kuat (`348_img_greencast.png`, `301_img_greencast.png`) blok 8×8 JPEG
   ikut terangkat. Karena MSR adalah selisih log, variasi kecil pada area nyaris konstan
   ikut diperbesar. Ini juga penyebab 32 citra dengan NIQE > 8 (maksimum 36,54).
3. **Area seragam besar kehilangan warna.** `651_img_bluecast.png`: air biru yang
   mendominasi frame menjadi abu-abu karena komponen frekuensi rendah (warna air)
   dianggap iluminasi dan dibuang. PSNR citra ini hanya 7,19 dB.
4. **Pencahayaan berlebih (over-brightening).** 71 dari 886 citra berakhir dengan
   `mean_after` > 0,7. Karena `simplest color balance` meregangkan persentil, citra yang
   aslinya sangat gelap ikut didorong ke tengah-atas histogram.
5. **Penurunan saturasi pada objek berwarna kuat.** `762_img_mild.png` (kipas laut kuning)
   menjadi keputihan; MSRCR menormalkan reflektansi sehingga warna dengan albedo tinggi
   kehilangan kejenuhan. Diperlukan penyesuaian saturasi pasca-proses yang **belum**
   termasuk dalam plan ini.
6. **Parameter `β`, `G`, `b` tidak bisa dipakai untuk menyetel hasil** (§5) karena regangan
   persentil menghapus semua transformasi affine per kanal. Penyetelan yang tersedia
   praktis hanya `σ`, bobot, `α` (efek kecil), dan persentase clip.
7. **Metrik full-reference menghukum MSRCR pada kelas yang ground truth-nya masih
   ber-cast** (bluecast, lowlight). Untuk paper, ini perlu dijelaskan sebagai perbedaan
   *tujuan* (MSRCR menormalkan warna; UIEB reference mempertahankan nuansa air), bukan
   semata sebagai kekalahan kualitas.

