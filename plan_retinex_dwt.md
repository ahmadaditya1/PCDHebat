# Plan Implementasi: Metode Hibrida Retinex + 2D DWT untuk Underwater Image Enhancement + Evaluasi 9 Metrik

Dokumen ini merupakan rancangan kerja komprehensif (*blueprint*) untuk implementasi dan evaluasi metode hibrida **Retinex + 2D DWT (Retinex-DWT)** pada proyek PCDHebat, melanjutkan riwayat pengerjaan metode sebelumnya:
1. `ekstraksi_fitur_kmeans_labeling_1.md` (Tahap 1: Ekstraksi 5 Fitur + K-Means K=6 + Pelabelan 890 Citra UIEB)
2. `implementasi_sgw_metrik_evaluasi_2.md` (Metode 1: Standard Gray World / SGW)
3. `dokumentasi_teknis_matematis_clahe_hsi_3.md` (Metode 2: CLAHE pada Ruang Warna HSI)
4. `implementasi_msrcr_metrik_evaluasi_4.md` (Metode 3: Multi-Scale Retinex with Color Restoration / MSRCR)
5. `implementasi_dwt_metrik_evaluasi_5.md` (Metode 4: 2D Haar DWT Denoising & Sharpening)
6. `implementasi_agw_1.md` & `implementasi_agw_retinex_metrik_evaluasi_6.md` (Metode 5: AGW murni & Hibrida AGW-Retinex)
7. `implementasi_agw_dwt_metrik_evaluasi_7.md` (Metode 6: Hibrida AGW + 2D DWT)

---

## 1. Konteks & Motivasi Ilmiah

Pada restorasi citra bawah air, terdapat dua masalah utama yang beroperasi pada domain berbeda:
1. **Ketidakseragaman Iluminasi & Efek Kabut (*Illumination Inhomogeneity & Haze*)**: Disebabkan oleh penyerapan dan pemantulan partikel air, membuat latar belakang berkabut dan area tertentu sangat gelap.
2. **Derau Frekuensi Tinggi & Kehilangan Ketajaman Tepi (*High-Frequency Noise & Blur*)**: Disebabkan oleh hamburan partikel (*scattering*) yang mengaburkan tepi detail serta menimbulkan derau acak.

### Evaluasi Kinerja Metode Tunggal Sebelumnya:
- **Retinex (MSR/MSRCR, `_4.md`)**:
  - *Keunggulan*: Sangat efektif menormalkan iluminasi dan menghilangkan kabut; mencapai PSNR tertinggi pada kelas *hazy* (17,88 dB).
  - *Kelemahan*: Menimbulkan **amplifikasi derau (*noise amplification*)** pada area gelap/seragam akibat operasi logaritmik, serta memicu **artefak *halo*** pada batas kontras tinggi (`_4.md` §9.1–9.2).
- **2D DWT (Haar, `_5.md`)**:
  - *Keunggulan*: Pemisahan frekuensi multi-skala yang sangat baik; dekomposisi ke sub-band aproksimasi $LL$ dan detail $\{LH, HL, HH\}$ memungkinkan *denoising* adaptif (Donoho soft-thresholding) dan penajaman tepi (*high-frequency gain boosting*). Meraih PSNR rata-rata tertinggi (21,06 dB).
  - *Kelemahan*: DWT murni tidak memodelkan fisika pembentukan citra bawah air (reflektansi vs iluminasi), sehingga pada citra berkabut tebal (*hazy*), kabut tidak terangkat tuntas.

### Sinergi Hibrida Retinex + 2D DWT:
Penggabungan **Retinex dan 2D DWT** menghasilkan sinergi komplementer:
- **Retinex** mengestimasi reflektansi dan meratakan iluminasi di domain intensitas.
- **2D DWT** secara langsung **menumpas derau yang dibangkitkan oleh Retinex** pada sub-band detail frekuensi tinggi ($LH, HL, HH$) melalui *wavelet shrinkage*, sekaligus menajamkan kembali tepi tekstur yang mengalami degradasi *halo*.
- Sub-band aproksimasi $LL$ diregangkan rentang dinamisnya untuk memperkuat kontras makro.

---

## 2. Arsitektur & Formulasi Matematis

Hibrida Retinex-DWT dirancang dalam arsitektur **kaskade multi-domain** dengan pelestarian rasio warna:

```
[Citra Masukan RGB: I_in ∈ [0, 1]³]
                │
                ├────────────────────────────────────────┐
                │                                        │
                ▼                                        │ (Krominans Asli)
┌──────────────────────────────────────────────────┐     │
│  TAHAP 1: EKSTRAKSI & MULTI-SCALE RETINEX (MSR)  │     │
│  - Intensitas awal: V = mean(R, G, B)            │     │
│  - MSR multi-skala: σ ∈ {15, 80, 250}, w = 1/3   │     │
│  - Konvolusi Gaussian via FFT 1D separable       │     │
│  - Normalisasi awal: V_msr ∈ [0, 1]              │     │
└──────────────────────────────────────────────────┘     │
                │                                        │
                ▼ V_msr (Iluminasi Rata, Bebas Haze)     │
┌──────────────────────────────────────────────────┐     │
│  TAHAP 2: 2D HAAR DWT DENOISING & SHARPENING     │     │
│  - Dekomposisi: V_msr ──DWT2──> {LL, LH, HL, HH} │     │
│  - Sub-band LL: Peregangan persentil 1%-99% (x2) │     │
│  - Sub-band detail {LH, HL, HH}:                 │     │
│      * Estimasi noise Donoho: σ = median|HH|/0.6745│   │
│      * Soft-thresholding: τ = σ * sqrt(2 ln N)   │     │
│      * Detail boosting: gain γ = 1.4             │     │
│  - Rekonstruksi: V_enh = IDWT2(LL_enh, details)  │     │
└──────────────────────────────────────────────────┘     │
                │                                        │
                ▼ V_enh (Tajam, Kontras, Bebas Noise)    │
┌──────────────────────────────────────────────────┐     │
│  TAHAP 3: REKONSTRUKSI WARNA (COLOR RATIO)       │     │
│  - Rasio: r = V_enh / max(V, 1e-3)               │     │
│  - Batasan rasio aman: r = min(r, 32.0)          │     │
│  - Output: I_out = clip(I_in * r, 0, 1)          │◄────┘
└──────────────────────────────────────────────────┘
                │
                ▼
      [Citra Hasil: I_out]
```

### 2.1 Tahap 1: Multi-Scale Retinex pada Kanal Intensitas
1. Ekstraksi intensitas:
   $$V(x, y) = \frac{R(x, y) + G(x, y) + B(x, y)}{3}$$
2. Multi-Scale Retinex (MSR):
   $$\text{MSR}(x, y) = \sum_{k=1}^3 w_k \Big( \ln(V(x, y) + \epsilon) - \ln\big((G_{\sigma_k} * V)(x, y) + \epsilon\big) \Big)$$
   dengan $\sigma \in \{15, 80, 250\}$, $w_k = 1/3$, $\epsilon = 10^{-6}$. Konvolusi dikerjakan dengan FFT 1D separable (border reflect).
3. Normalisasi awal:
   $$V_{\text{msr}}(x, y) = \operatorname{clip}\left( \frac{\text{MSR}(x, y) - \text{MSR}^{(p)}}{\text{MSR}^{(100-p)} - \text{MSR}^{(p)} + \epsilon}, \, 0, \, 1 \right), \quad p = 1.0\%$$

### 2.2 Tahap 2: 2D Haar DWT Filtering & Sharpening
1. Dekomposisi 2D Haar DWT 1-level pada $V_{\text{msr}}$:
   $$\{LL, LH, HL, HH\} = \operatorname{DWT2}(V_{\text{msr}})$$
2. Peregangan kontras sub-band aproksimasi $LL$:
   $$LL_{\text{enh}} = \operatorname{clip}\left( \frac{LL - LL^{(p)}}{LL^{(100-p)} - LL^{(p)} + \epsilon}, \, 0, \, 1 \right) \times 2.0$$
3. Penekanan derau (*Donoho Soft-Thresholding*) dan penguatan detail pada $LH, HL, HH$:
   $$\hat{\sigma} = \frac{\operatorname{median}(|HH|)}{0.6745}, \qquad \tau = \hat{\sigma} \sqrt{2 \ln(\text{size}(HH))}$$
   $$D_{\text{clean}} = \gamma \cdot \operatorname{sgn}(D) \max(|D| - \tau, \, 0), \quad \forall D \in \{LH, HL, HH\}, \quad \gamma = 1.4$$
4. Rekonstruksi Inverse DWT:
   $$V_{\text{enh}} = \operatorname{IDWT2}(LL_{\text{enh}}, LH_{\text{clean}}, HL_{\text{clean}}, HH_{\text{clean}})$$

### 2.3 Tahap 3: Rekonstruksi Warna Berbasis Rasio
Untuk mempertahankan rasio spektral asli dan menghindari pergeseran warna abnormal:
$$r(x, y) = \min\left( \frac{V_{\text{enh}}(x, y)}{\max(V(x, y), \, 10^{-3})}, \; 32.0 \right)$$
$$I_{\text{out}, c}(x, y) = \operatorname{clip}(I_{\text{in}, c}(x, y) \cdot r(x, y), \, 0, \, 1)$$
*Catatan Penting*: Nilai $V_{\text{floor}} = 10^{-3}$ dan $r_{\text{max}} = 32.0$ diadopsi dari temuan `_7.md` §2.3 untuk mencegah piksel gelap meledak menjadi bintik putih.

---

## 3. Desain Arsitektur Kode & Struktur File

Sesuai konvensi standar proyek `PCDHebat`:

```
PCDHebat/
├── src/
│   └── Metode/
│       ├── Retinex_DWT.py            # Modul algoritma Hibrida NumPy murni
│       ├── retinex_dwt_eval.py       # Runner evaluasi 886 citra (CLI, multi-shard, checkpoint)
│       ├── metrics.py                # Modul 9 metrik evaluasi
│       ├── komparasi.py              # Pembuat tabel perbandingan otomatis
│       └── niqe_params.npz           # Parameter model NIQE
├── Dataset/
│   ├── manual-890/                   # 886 citra masukan berlabel (6 kelas)
│   ├── reference-890/                # 887 citra referensi bersih
│   ├── raw-890/                      # 890 citra degradasi asli (acuan hash MD5)
│   └── hasil/
│       ├── retinex_dwt/              # 886 citra hasil PNG
│       ├── metrik_retinex_dwt.csv    # 886 baris metrik per citra (19 kolom)
│       ├── ringkasan_metrik_retinex_dwt.csv # Agregat Mean, Median, Std per kelas
│       ├── grafik_metrik_retinex_dwt.png    # Visualisasi grid 3x3 metrik
│       ├── contoh_hasil_retinex_dwt.png     # Sampel visual Input | Retinex-DWT | Reference
│       ├── ablation_retinex_dwt.csv         # Hasil ablasi intensitas vs per-kanal
│       ├── komparasi_metode.csv             # Tabel komparasi 10 metode ter-update
│       └── komparasi_menang_per_citra.csv   # Hitungan menang per citra vs baseline SGW
└── implementasi_retinex_dwt_metrik_evaluasi_8.md # Dokumen teknis laporan lengkap tahap 8
```

---

## 4. Protokol Evaluasi 9 Metrik

Evaluasi dilakukan menggunakan `src/Metode/metrics.py`:
- **4 Metrik Full-Reference (FR)**:
  1. `MSE` $\downarrow$: Rata-rata galat kuadratik skala 0–255.
  2. `PSNR` $\uparrow$: Rasio sinyal puncak terhadap derau (dB).
  3. `SSIM` & `SSIM-RGB` $\uparrow$: Kemiripan struktur dan korelasi spasial.
  4. `PCQI` $\uparrow$: Kualitas kontras adaptif patch berbasis sistem visual manusia.
- **5 Metrik No-Reference (NR)**:
  5. `UIQM` $\uparrow$: Kualitas citra bawah air (UICM, UISM, UIConM).
  6. `UCIQE` $\uparrow$: Kualitas warna bawah air pada ruang CIELab.
  7. `AG` $\uparrow$: Rata-rata gradien (ketajaman tepi detail/tekstur).
  8. `IE` $\uparrow$: Entropi informasi intensitas (maksimal 8 bit).
  9. `NIQE` $\downarrow$: Tingkat kenaturalan statistik citra alami.

---

## 5. Rencana Tahapan Eksekusi (Fase 0 s/d 6)

### Fase 0 — Verifikasi Primitif & Lingkungan
- Pastikan lingkungan eksekusi (Python / NumPy murni) siap tanpa dependensi eksternal.
- Verifikasi pemanggilan fungsi `dwt2` dan `idwt2` dari `DWT.py` serta `gaussian_blur` via FFT dari `MSRCR.py`.

### Fase 1 — Implementasi Modul Algoritma (`src/Metode/Retinex_DWT.py`)
- Buat fungsi:
  - `load(path)` & `save(path, img)`.
  - `msr_stage_intensity(v, sigmas, clip_pct)`: Multi-Scale Retinex pada intensitas.
  - `dwt_stage_intensity(v, gain, clip_pct)`: DWT soft-thresholding & boosting pada intensitas.
  - `enhance(img, sigmas, gain, clip_pct, variant)`: Pipeline lengkap dengan opsi `variant="intensity"` (utama) dan `variant="perchannel"` (ablasi).
  - `_self_test()`: Uji mandiri numerik (rekonstruksi sempurna DWT galat $< 10^{-12}$, pelestarian rasio warna, penanganan citra seragam, ketiadaan NaN/inf, batasan $r \le 32.0$).

### Fase 2 — Uji Kualitatif 6 Citra Representatif & Ablasi 60 Citra
- Uji coba pada 6 citra acuan dari masing-masing kelas degradasi:
  1. `100_img_bluecast.png` (*bluecast*)
  2. `539_img_greencast.png` (*greencast*)
  3. `101_img_hazy.png` (*hazy*)
  4. `755_img_lowlight.png` (*lowlight*)
  5. `10139_img_mixed.png` (*mixed*)
  6. `116_img_mild.png` (*mild*)
- Jalankan studi ablasi pada 60 citra (10 citra per kelas) untuk membandingkan varian *intensitas + rasio* vs *per-kanal RGB*. Simpan hasil ke `Dataset/hasil/ablation_retinex_dwt.csv`.

### Fase 3 — Implementasi Runner Evaluasi (`src/Metode/retinex_dwt_eval.py`)
- Bangun runner evaluasi dengan fitur:
  - Pencocokan pasangan berbasis hash MD5 via `build_pairs()` (886 pasangan terverifikasi).
  - Mekanisme *checkpoint/resume* otomatis.
  - Dukungan eksekusi paralel multi-shard (`--shards 8 --shard <i> --suffix "_s<i>"` dan `--merge`).
  - Opsi CLI `--limit`, `--offset`, `--summary`, `--ablation`.
- Jalankan *Smoke Test 25 citra* (`--limit 25`) untuk memastikan seluruh 19 kolom terisi valid tanpa NaN/inf.

### Fase 4 — Evaluasi Penuh 886 Citra
- Eksekusi penuh 886 citra dataset UIEB menggunakan 8 shard paralel:
  - Hasilkan 886 citra hasil PNG di `Dataset/hasil/retinex_dwt/`.
  - Simpan metrik per citra ke `Dataset/hasil/metrik_retinex_dwt.csv`.
- Validasi data: pastikan 886 baris unik, 0 sel kosong, dan distribusi label sesuai dataset asli.

### Fase 5 — Agregasi Statistik & Refresh Tabel Komparasi
- Jalankan agregasi dengan argumen `--summary`:
  - Hitung Mean, Median, dan Std ke `Dataset/hasil/ringkasan_metrik_retinex_dwt.csv`.
  - Render grafik metrik $3 \times 3$ ke `Dataset/hasil/grafik_metrik_retinex_dwt.png`.
  - Render montase perbandingan visual ke `Dataset/hasil/contoh_hasil_retinex_dwt.png`.
- Jalankan `python src/Metode/komparasi.py` untuk menyegarkan `komparasi_metode.csv` (menjadi 10 metode) dan `komparasi_menang_per_citra.csv`.

### Fase 6 — Dokumentasi Laporan Lengkap
- Susun dokumen komprehensif `implementasi_retinex_dwt_metrik_evaluasi_8.md` yang memuat:
  - Log langkah kerja berurutan.
  - Formulasi teknis matematis.
  - Tabel hasil metrik per kelas dan keseluruhan.
  - Tabel komparasi head-to-head 10 metode (SGW, AGW, CLAHE, MSRCR, DWT, AGW-Retinex, AGW-DWT, ARW-UIE, Retinex-DWT).
  - Analisis mendalam: apakah DWT berhasil menumpas noise Retinex dan bagaimana trade-off antara PSNR, PCQI, AG, dan NIQE.

---

## 6. Kriteria Keberhasilan (Acceptance Criteria)

1. **Portabilitas & Integritas Kode**:
   - `Retinex_DWT.py` berjalan mandiri dengan NumPy murni tanpa paket eksternal (PIL hanya untuk I/O).
   - Uji mandiri `_self_test()` lolos 100% (galat rekonstruksi DWT $< 10^{-12}$, rasio warna terjaga, batasan rasio $r \le 32.0$ terpenuhi).
2. **Kelengkapan Evaluasi**:
   - 886 citra `manual-890` terproses lengkap dan tersimpan di `Dataset/hasil/retinex_dwt/`.
   - `Dataset/hasil/metrik_retinex_dwt.csv` terisi tepat 886 baris tanpa NaN, inf, atau sel kosong.
3. **Agregasi & Visualisasi**:
   - `ringkasan_metrik_retinex_dwt.csv`, `grafik_metrik_retinex_dwt.png`, dan `contoh_hasil_retinex_dwt.png` ter-generate sempurna.
   - `Dataset/hasil/komparasi_metode.csv` memuat 10 metode secara lengkap.
4. **Dokumentasi Ilmiah**:
   - Terbit dokumen log lengkap `implementasi_retinex_dwt_metrik_evaluasi_8.md` dengan analisis perbandingan komparatif yang objektif dan transparan.
