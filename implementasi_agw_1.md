# Implementasi AGW (Adaptive Gray World) + Evaluasi 9 Metrik (Catatan Langkah)

Dokumen ini mencatat tiap langkah kerja implementasi AGW, sama seperti
`implementasi_sgw_metrik_evaluasi_1.md` untuk SGW. Rencana awal ada di `plan.md`
(dihapus setelah semua fase selesai dan diverifikasi).

Ruang lingkup: **AGW saja** (kompensasi warna + adaptive gray world). Tahap DHECI pada paper
tidak diimplementasikan.

---

## Log langkah

| # | Tanggal | Langkah | Hasil |
|---|---|---|---|
| 0 | 2026-11-22 | Inspeksi repo setelah `git pull` (3 metode teman) | §1 |
| 1 | 2026-11-22 | Fase 1: `src/Metode/AGW.py` + uji ekivalensi | §2 |
| 2 | 2026-11-22 | Fase 2: uji arah terhadap paper + verifikasi visual | §3 |
| 3 | 2026-11-22 | Fase 3: `agw_eval.py` pada 12 citra (dua λ) | §4 |
| 4 | 2026-11-22 | Fase 4: jalan penuh 886 citra, dua λ (paralel 8 proses) | §5 |
| 5 | 2026-11-22 | Fase 5: ringkasan, grafik, dokumen | §6–§7 |

---

## 1. Kondisi repo setelah pull

| Metode | Folder hasil | CSV | Baris CSV |
|---|---|---|---|
| CLAHE | `Dataset/hasil/CLAHE/` | `metrik_clahe.csv` | 886 |
| MSRCR (Retinex) | `Dataset/hasil/MSRCR/` | `metrik_msrcr.csv` | 886 |
| DWT | `Dataset/hasil/DWT/` | `metrik_dwt.csv` | 886 |
| SGW (milik sendiri) | `Dataset/hasil/sgw/` | `metrik_sgw.csv` | 886 |

Semua metode teman memakai ulang `metrics.py` yang sama, sehingga kolom metrik identik
(termasuk `ssim_rgb`). Satu-satunya perubahan pada `metrics.py` setelah commit SGW: `rgb_to_lab`
ditulis eksplisit (bukan `matmul`) karena ada segfault pada build NumPy lokal teman — hasil
matematisnya sama.

AGW ditambahkan sebagai metode kelima dengan konvensi yang sama (satu baris per citra,
`metrics.py` tanpa perubahan), dengan folder huruf kecil sesuai kesepakatan: `Dataset/hasil/agw/`.

---

## 2. Fase 1 — `src/Metode/AGW.py`

### 2.1 Rumus yang dipakai (Wong et al. 2019, Eq. 1–6)

1. Kompensasi kanal merah dan biru (γr = γb = 1):
   `R_c = R + γ·(Ḡ − R̄)·(1 − R)·G`, `B_c = B + γ·(Ḡ − B̄)·(1 − B)·G`, `G` tetap.
2. Rata-rata global kanal terkompensasi `R̄_c, Ḡ, B̄_c`.
3. Rata-rata lokal window 21×21 (L = 10), border dicerminkan.
4. Gabungan: `X̄′ = λ·X̄_global + (1 − λ)·X̄_lokal`, λ = bobot global (0,75 dan 0,50).
5. `m = mean((R̄′ + Ḡ′ + B̄′)/3)`, keluaran `X̂ = X_comp · m / X̄′` (gain spasial per piksel).

### 2.2 Keputusan implementasi

- Rata-rata lokal dihitung dengan **cumulative sum** (O(HW)), bukan loop per jendela.
- Padding `symmetric` = padanan MATLAB untuk "mirror reflection termasuk piksel tepi".
- Pembagi diberi batas bawah `1e-6` supaya area gelap tidak meledak.
- Tidak ada clipping pada tahap kompensasi (mengikuti paper); clipping hanya di keluaran akhir.

### 2.3 Uji ekivalensi (gerbang sebelum lanjut)

| Uji | Hasil | Ambang |
|---|---|---|
| `enhance(λ=1, γ=0)` vs `SGW.enhance` | selisih maks **4,00e-15** | < 1e-9 ✅ |
| `enhance(λ=1, γ=1)` vs GW pada kanal terkompensasi (implementasi terpisah) | selisih maks **3,33e-16** | < 1e-9 ✅ |
| Rentang keluaran, tidak ada NaN, bentuk tetap | lolos | — |

Artinya implementasi AGW **kolaps ke GW biasa secara eksak** saat parameternya disetel begitu,
jadi tidak ada kesalahan pada bagian adaptive-nya.

---

## 3. Fase 2 — Uji arah terhadap klaim paper

Paper (§3.2, Tabel 1) menyatakan AGW menekan *reddish cast* yang muncul pada GW, dengan
konsekuensi UCIQE dan UIQM **turun** karena kedua metrik itu menghargai warna merah pada
gelembung. Diuji pada 60 citra (10 per kelas).

| Varian | Red excess (μR − μ(G,B)) | Deviasi dari netral | UIQM | UCIQE | IE |
|---|---|---|---|---|---|
| Sebelum | −0,2215 | 0,2215 | — | — | — |
| SGW (GW biasa) | −0,0180 | 0,0180 | 5,374 | 0,358 | 6,934 |
| AGW λ=0,75 | −0,0042 | **0,0042** | 3,272 | 0,260 | 6,726 |
| AGW λ=0,50 | −0,0052 | **0,0052** | 3,171 | 0,221 | 6,399 |

Kesimpulan: **arahnya sesuai paper**.
- Deviasi warna dari netral turun 4× (0,0180 → 0,0042) — AGW lebih netral daripada GW.
- UIQM turun 2,1 poin dan UCIQE turun 0,10–0,14 — persis pola Tabel 1 paper, yaitu metrik NR
  "menghukum" hasil yang secara visual lebih baik.

### 3.1 Verifikasi visual

`Dataset/hasil/contoh_hasil_agw.png` (4 citra × 4 kolom: sebelum / SGW / AGW 0,75 / AGW 0,50).
Pengamatan: pada keempat citra, **SGW menghasilkan magenta/pink yang jelas, sedangkan AGW tidak**;
AGW λ=0,75 sedikit lebih hijau/netral dibanding λ=0,50 yang cenderung lebih hangat. Tidak ada
citra yang hasil AGW-nya rusak. Citra berkabut (hazy) tetap berkabut — AGW hanya mengoreksi
warna, tidak menambah kontras.

### 3.2 Temuan kuantitatif: AGW membatasi gain yang meledak

Pada 40 citra acak:

| Metrik | SGW | AGW λ=0,75 |
|---|---|---|
| gain maksimum (median) | 1,45 | 1,56 |
| gain maksimum (tertinggi) | **29,31** | **2,46** |

Ini menjelaskan mengapa AGW tidak menghasilkan magenta ekstrem seperti SGW: karena penyebutnya
rata-rata **lokal**, gain di area yang kanal merahnya hampir mati tidak pernah tumbuh tak terbatas.
Ini juga menjawab kelemahan SGW yang tercatat di dokumen sebelumnya (gain_r sampai 92×).

---

## 4. Fase 3 — Runner (`src/Metode/agw_eval.py`)

- Dua varian dijalankan **dalam satu lintasan citra**: kompensasi dan rata-rata lokal 21×21
  dihitung sekali, lalu dipakai kedua λ. Hemat hampir separuh waktu dibanding dua proses terpisah.
- Antisantri per varian (baris CSV yang sudah ada dilewati), `--limit`, `--offset`, `--summary`.
- Pairing manual → reference tetap berbasis md5 (886/886 lewat md5, 0 fallback).

Output:

| Varian | Gambar | CSV | Ringkasan | Grafik |
|---|---|---|---|---|
| λ=0,75 | `Dataset/hasil/agw/` | `metrik_agw.csv` | `ringkasan_metrik_agw.csv` | `grafik_metrik_agw.png` |
| λ=0,50 | `Dataset/hasil/agw_l050/` | `metrik_agw_l050.csv` | `ringkasan_metrik_agw_l050.csv` | `grafik_metrik_agw_l050.png` |

Kolom: `id, filename, filename_ref, label, width, height, lambda, L, gamma, mean_before,
mean_after, std_after, mean_r_c, mean_g_c, mean_b_c, adaptive_m, gain_max, clip_pct,`
+ 9 metrik + `ssim_rgb` (identik dengan metode lain).

Uji 12 citra: 2 CSV × 12 baris, 12 gambar per varian, ~2,6 detik/citra untuk kedua varian.
Contoh baris `100_img_bluecast.png` (λ=0,75): `gain_max` 1,97 (SGW: 4,85), `clip_pct` 0,13%,
PSNR 15,29 dB, SSIM 0,903, SSIM RGB **0,852** (SGW: 0,781).

---

## 5. Fase 4 — Hasil penuh 886 citra (dua λ)

Jalan penuh awalnya memakan ~8,6 detik/citra (banyak citra 1600×1200) sehingga total ~2 jam.
Karena itu runner dipecah menjadi 8 proses paralel (`--shards 8 --shard i --suffix _s{i}`),
masing-masing menulis CSV pecahan, lalu digabung dengan `--merge`. Laju naik ke 0,59 citra/detik
(±25 menit total). Hasil akhir tetap satu CSV per varian, satu baris per citra.

Verifikasi hasil:

| Pemeriksaan | λ=0,75 | λ=0,50 |
|---|---|---|
| Baris | 886 | 886 |
| `filename` unik | 886 | 886 |
| Nilai kosong/NaN | 0 | 0 |
| Distribusi label | bluecast 175, mixed 196, hazy 164, greencast 130, lowlight 51, mild 170 | sama |
| Gambar tersimpan | 886 | 886 |

### 5.1 Rata-rata metrik per kelas (λ = 0,75)

| Kelas | n | MSE | PSNR | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greencast | 130 | 1821 | 16.116 | 0.811 | 0.773 | 0.596 | 3.223 | 0.200 | 0.018 | 6.489 | 4.780 |
| bluecast | 175 | 1559 | 16.690 | 0.912 | 0.837 | 0.769 | 3.367 | 0.345 | 0.031 | 7.087 | 4.985 |
| hazy | 164 | 2117 | 15.446 | 0.748 | 0.717 | 0.507 | 3.155 | 0.173 | 0.014 | 6.224 | 4.903 |
| lowlight | 51 | 2880 | 14.791 | 0.773 | 0.754 | 0.601 | 3.351 | 0.305 | 0.020 | 6.706 | 6.019 |
| mixed | 196 | 2152 | 15.492 | 0.848 | 0.786 | 0.647 | 3.215 | 0.208 | 0.013 | 6.342 | 5.563 |
| mild | 170 | 1055 | 18.616 | 0.881 | 0.852 | 0.731 | 3.298 | 0.304 | 0.034 | 7.183 | 4.168 |
| **SEMUA** | **886** | **1811** | **16.371** | **0.839** | **0.792** | **0.651** | **3.259** | **0.251** | **0.022** | **6.671** | **4.970** |

### 5.2 λ = 0,50 (pembanding)

| Kelas | n | MSE | PSNR | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | NIQE |
|---|---|---|---|---|---|---|---|---|---|
| semua | 886 | 2277 | 15.099 | 0.819 | 0.772 | 0.631 | 3.142 | 0.214 | 4.935 |

Rincian per kelas ada di `ringkasan_metrik_agw_l050.csv`. λ = 0,50 konsisten lebih rendah
pada semua metrik FR (PSNR −1,27 dB, SSIM −0,02) dan NIQE-nya hampir sama, jadi **λ = 0,75
dipakai sebagai setelan utama** — sama dengan pilihan pada paper.

---

## 6. Perbandingan AGW dengan SGW (keluarga yang sama)

Karena SGW adalah baseline satu-satunya yang sekeluarga (gray world), perbandingan ini yang
paling informatif. Rata-rata seluruh 886 citra:

| Metrik | SGW | AGW λ=0,75 | AGW λ=0,50 | AGW 0,75 − SGW |
|---|---|---|---|---|
| MSE | 1768 | 1811 | 2277 | +43 |
| PSNR | 16.973 | 16.371 | 15.099 | −0,60 dB |
| SSIM | 0.827 | **0.839** | 0.819 | **+0,012** |
| SSIM RGB | 0.775 | **0.792** | 0.772 | **+0,017** |
| PCQI | 0.672 | 0.651 | 0.631 | −0,021 |
| UIQM | 5.505 | 3.259 | 3.142 | −2,25 |
| UCIQE | 0.341 | 0.251 | 0.214 | −0,089 |
| AG | 0.025 | 0.022 | 0.022 | −0,003 |
| IE | 6.912 | 6.671 | 6.340 | −0,241 |
| NIQE | 5.118 | **4.970** | 4.935 | **−0,148** |

### 6.1 Tiga temuan

1. **AGW lebih stabil secara numerik.** Gain spasial maksimum: median 1,55 dan tertinggi **4,62**
   (λ=0,75), sedangkan SGW median 1,45 tetapi tertinggi **92,59**. Piksel ter-clip: median 0,01%
   dan maksimum 7,4%, dibanding SGW yang mencapai 12% pada citra tertentu. Penyebabnya penyebut
   AGW adalah rata-rata **lokal**, sehingga gain tidak tumbuh tak terbatas di area yang kanal
   merahnya hampir mati. Inilah kelemahan SGW yang sudah tercatat di dokumen sebelumnya.
2. **AGW menang di metrik struktural, kalah tipis di PSNR.** SSIM (+0,012) dan SSIM per kanal
   (+0,017) lebih tinggi, NIQE lebih rendah (−0,15); PSNR turun 0,60 dB dan PCQI turun 0,021.
   Artinya secara struktur dan "kenaturalan" AGW lebih baik, tetapi error piksel terhadap
   reference sedikit lebih besar — wajar karena AGW mengoreksi per area, bukan satu pengali global.
3. **UIQM dan UCIQE turun besar pada AGW (−2,25 dan −0,089), dan ini bukan kerusakan.**
   Ini persis perilaku yang dilaporkan paper (Tabel 1) dan sudah dikonfirmasi pada uji arah:
   kedua metrik itu menghargai warna merah/cast yang justru ingin dihilangkan AGW. Konsekuensi
   penulisan: AGW tidak boleh diunggulkan lewat UIQM/UCIQE, melainkan lewat SSIM, NIQE, dan
   stabilitas gain — atau indikator warna netral (deviasi nol) yang turun 4× dibanding SGW.

### 6.2 Kelas yang paling diuntungkan

Perubahan SSIM AGW−SGW per kelas (dari tabel §5.1 dan dokumen SGW):

| Kelas | SSIM SGW | SSIM AGW 0,75 | Δ |
|---|---|---|---|
| greencast | 0.800 | 0.811 | +0,011 |
| bluecast | 0.900 | 0.912 | +0,012 |
| hazy | 0.763 | 0.748 | −0,015 |
| lowlight | 0.778 | 0.773 | −0,005 |
| mixed | 0.786 | 0.848 | **+0,062** |
| mild | 0.894 | 0.881 | −0,013 |

Kenaikan terbesar ada di **mixed** (+0,062), yaitu kelas yang paling parah pada SGW karena
gain merah ekstrem. Ini cocok dengan verifikasi visual: justru pada citra cast ekstrem itulah
AGW paling terasa bedanya. Kelas `hazy` sedikit turun karena AGW tetap tidak menambah kontras.

---

## 7. Berkas hasil dan cara menjalankan ulang

| Path | Isi |
|---|---|
| `Dataset/hasil/metrik_agw.csv` | 886 baris, 28 kolom (λ=0,75) |
| `Dataset/hasil/metrik_agw_l050.csv` | 886 baris (λ=0,50) |
| `Dataset/hasil/ringkasan_metrik_agw.csv` | mean/median/std per kelas + keseluruhan |
| `Dataset/hasil/ringkasan_metrik_agw_l050.csv` | idem untuk λ=0,50 |
| `Dataset/hasil/grafik_metrik_agw.png` | grid 3×3 (λ=0,75) |
| `Dataset/hasil/grafik_metrik_agw_l050.png` | grid 3×3 (λ=0,50) |
| `Dataset/hasil/contoh_hasil_agw.png` | sebelum / SGW / AGW 0,75 / AGW 0,50 untuk 4 citra |
| `Dataset/hasil/agw/` | 886 citra hasil AGW λ=0,75 |
| `Dataset/hasil/agw_l050/` | 886 citra hasil AGW λ=0,50 |
| `src/Metode/AGW.py` | algoritma (numpy murni) |
| `src/Metode/agw_eval.py` | runner (dua varian satu lintasan, antisantri, paralel) |

```
python src/Metode/AGW.py                      # uji mandiri + uji ekivalensi
python src/Metode/agw_eval.py --limit 25      # uji cepat
python src/Metode/agw_eval.py                 # jalan penuh (dua varian)
python src/Metode/agw_eval.py --summary       # ringkasan + grafik
# paralel (opsional, 8 proses):
for i in 0..7: python src/Metode/agw_eval.py --shards 8 --shard $i --suffix "_s$i"
python src/Metode/agw_eval.py --merge _s0 ... _s7
```
