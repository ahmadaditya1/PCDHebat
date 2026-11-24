# Plan Implementasi: Metode Hibrida AGW-Retinex untuk Underwater Image Enhancement + Evaluasi 9 Metrik

Dokumen ini merupakan rancangan kerja komprehensif (*blueprint*) untuk implementasi dan evaluasi metode hibrida **AGW (Adaptive Gray World) + Retinex** pada proyek PCDhebat, melanjutkan riwayat metode sebelumnya:
1. `ekstraksi_fitur_kmeans_labeling_1.md` (Tahap 1: Ekstraksi 5 Fitur + K-Means K=6 + Pelabelan 890 Citra UIEB)
2. `implementasi_sgw_metrik_evaluasi_2.md` (Metode 1: Standard Gray World / SGW)
3. `dokumentasi_teknis_matematis_clahe_hsi_3.md` (Metode 2: CLAHE pada Ruang Warna HSI)
4. `implementasi_msrcr_metrik_evaluasi_4.md` (Metode 3: Multi-Scale Retinex with Color Restoration / MSRCR)
5. `implementasi_dwt_metrik_evaluasi_5.md` / `plan_dwt.md` (Metode 4: 2D Haar DWT)
6. `implementasi_agw_1.md` (Metode 5: Adaptive Gray World / AGW murni)
7. `dokumentasi_teknis_matematis_arw_uie.md` (Metode Hibrida 3-Domain ARW-UIE: AGW + Retinex + DWT + Pyramidal Fusion)

---

## 1. Konteks & Motivasi Ilmiah

Pada restorasi dan peningkatan citra bawah air (*Underwater Image Enhancement*), degradasi citra dipicu oleh dua fenomena fisis independen:
1. **Atenuasi Spektral Selektif (*Selective Absorption*)**: Kanal merah diserap paling kuat oleh molekul air, disusul kanal biru atau hijau tergantung kedalaman dan tipe air. Hal ini menyebabkan distorsi warna (*color cast*) dominan hijau atau biru.
2. **Hamburan Cahaya (*Scattering*) & Pencahayaan Tak Merata (*Non-Uniform Illumination*)**: Hamburan ke depan dan belakang (*forward/backward scattering*) menciptakan efek kabut air (*haze*), degradasi kontras global, dan detail gelap yang tenggelam.

### Perbandingan Karakter Metode Tunggal:

| Metode | Domain Pemrosesan | Keunggulan Utama | Kelemahan Utama |
| :--- | :--- | :--- | :--- |
| **AGW (Wong et al., 2019)** | Spasial Gabungan (Global + Lokal Box Mean) | Efektif mengoreksi *color cast* tanpa memicu *magenta/pink tint* ekstrem berkat rata-rata lokal adaptif. | **Hanya mengoreksi warna**; tidak melakukan peningkatan kontras lokal maupun penghilangan kabut (*hazy* tetap kabur). |
| **Retinex (MSR / MSRCR)** | Logaritmik Multi-Skala Spasial | Sangat kuat mengestimasi iluminasi, menghilangkan kabut (*dehazing*), dan mengangkat detail area gelap. | Rentan memicu **artefak halo**, penguatan derau (*noise amplification*), dan distorsi warna jika diaplikasikan pada citra ber-cast parah. |
| **Hibrida AGW-Retinex (Usulan)** | **Kaskade 2-Tahap: Warna $\rightarrow$ Iluminasi & Kontras** | **Sinergi Optimal**: AGW menetralkan warna dan memulihkan kanal merah/biru terlebih dahulu; Retinex kemudian meratakan pencahayaan dan memaksimalkan kontras tanpa distorsi warna. | Keseimbangan rasio intensitas perlu dijaga agar tidak terjadi saturasi berlebih (*over-exposure*). |

---

## 2. Arsitektur & Formulasi Matematis Metode Hibrida

Metode Hibrida AGW-Retinex dirancang dalam arsitektur **kaskade sekuensial dua tahap (*two-stage cascaded hybrid*)** dengan pelestarian krominans:

```
[Citra Masukan RGB: I_in ∈ [0, 1]³]
                │
                ▼
┌────────────────────────────────────────────────────────┐
│  TAHAP 1: ADAPTIVE GRAY WORLD (AGW) - Domain Warna     │
│  - Kompensasi atenuasi kanal R & B berbasis kanal G    │
│  - Estimasi rata-rata global & rata-rata lokal 21x21   │
│  - Penyeimbangan warna adaptif (bobot λ = 0.75)        │
└────────────────────────────────────────────────────────┘
                │
                ▼ I_AGW (Warna Netral & Alami)
┌────────────────────────────────────────────────────────┐
│  TAHAP 2: MULTI-SCALE RETINEX (MSR) - Domain Iluminasi │
│  - Ekstraksi kanal Intensitas/Luminansi: V = mean(RGB) │
│  - Dekomposisi logaritmik multi-skala σ ∈ {15, 80, 250}│
│  - Perataan iluminasi & estimasi reflektansi           │
│  - Peregangan kontras dinamis persentil p = 1%         │
└────────────────────────────────────────────────────────┘
                │
                ▼ V_enh (Intensitas Dipertajam Bebas Haze)
┌────────────────────────────────────────────────────────┐
│  TAHAP 3: REKONSTRUKSI WARNA (Color Ratio Preservation)│
│  - Rasio penguatan: r(x, y) = V_enh / (V + ε)          │
│  - Penyesuaian akhir: I_out = clip(I_AGW * r, 0, 1)    │
└────────────────────────────────────────────────────────┘
                │
                ▼
[Citra Hasil Akhir I_out]
```

### 2.1 Tahap 1: Adaptive Gray World (AGW) — Domain Warna

Mengikuti formulasi Wong et al. (2019), Persamaan (1) sampai (6):
1. **Kompensasi Kanal Merah dan Biru**:
   $$R_c(x, y) = R(x, y) + \gamma (\bar{G} - \bar{R})(1 - R(x, y))G(x, y)$$
   $$G_c(x, y) = G(x, y)$$
   $$B_c(x, y) = B(x, y) + \gamma (\bar{G} - \bar{B})(1 - B(x, y))G(x, y)$$
   dengan parameter default $\gamma = 1.0$.

2. **Rata-rata Global dan Lokal**:
   - Rata-rata global kanal terkompensasi: $\bar{R}_{\text{glob}}, \bar{G}_{\text{glob}}, \bar{B}_{\text{glob}}$.
   - Rata-rata lokal $\bar{X}_{\text{loc}}(x, y)$ dihitung pada jendela $(2L+1) \times (2L+1)$ dengan $L = 10$ (jendela $21 \times 21$) menggunakan *integral image* / *cumulative sum 1D separable* (kompleksitas $O(HW)$).

3. **Penyeimbangan Warna Adaptif**:
   $$\bar{X}'(x, y) = \lambda \bar{X}_{\text{glob}} + (1 - \lambda) \bar{X}_{\text{loc}}(x, y), \quad \lambda = 0.75$$
   $$m(x, y) = \text{mean}\left(\frac{\bar{R}'(x, y) + \bar{G}'(x, y) + \bar{B}'(x, y)}{3}\right)$$
   $$I_{\text{AGW}, c}(x, y) = \operatorname{clip}\left( X_c(x, y) \cdot \frac{m(x, y)}{\bar{X}'_c(x, y) + \epsilon}, \; 0, \; 1 \right)$$

### 2.2 Tahap 2: Multi-Scale Retinex (MSR) — Domain Iluminasi

Dari citra $I_{\text{AGW}}$, intensitas luminansi diekstraksi untuk memisahkan iluminasi dari krominans:
$$V(x, y) = \frac{I_{\text{AGW}, R}(x, y) + I_{\text{AGW}, G}(x, y) + I_{\text{AGW}, B}(x, y)}{3}$$

Untuk mengestimasi reflektansi bebas dari ketidakmerataan iluminasi dan kabut:
1. **Multi-Scale Retinex pada Intensitas**:
   $$\text{MSR}(x, y) = \sum_{k=1}^N w_k \Big( \ln(V(x, y) + \epsilon) - \ln\big((G_{\sigma_k} * V)(x, y) + \epsilon\big) \Big)$$
   dengan $N = 3$, bobot $w_k = \frac{1}{3}$, skala Gaussian $\sigma \in \{15, 80, 250\}$.
   *Konvolusi Gaussian dikerjakan di domain frekuensi (FFT 1D separable) dengan padding pantul (reflect) untuk efisiensi tinggi dan bebas distorsi tepi.*

2. **Peregangan Kontras Dinamis (*Percentile Contrast Stretching*)**:
   Nilai persentil bawah $p$ ($1\%$) dan persentil atas $100-p$ ($99\%$) dipotong dan diregangkan linear ke rentang $[0, 1]$:
   $$V_{\text{enh}}(x, y) = \operatorname{clip}\left( \frac{\text{MSR}(x, y) - \text{MSR}^{(p)}}{\text{MSR}^{(100-p)} - \text{MSR}^{(p)} + \epsilon}, \; 0, \; 1 \right)$$

### 2.3 Tahap 3: Rekonstruksi Warna (*Color Ratio Preservation*)

Untuk memadukan ketajaman kontras hasil Retinex dengan keseimbangan warna alami hasil AGW:
$$I_{\text{out}, c}(x, y) = \operatorname{clip}\left( I_{\text{AGW}, c}(x, y) \cdot \frac{V_{\text{enh}}(x, y)}{V(x, y) + \epsilon}, \; 0, \; 1 \right)$$

*Prinsip Matematis*: Dengan menskalakan kanal RGB AGW secara proporsional terhadap rasio intensitas baru, rasio spektral $\frac{R}{G}$ dan $\frac{B}{G}$ dari AGW tetap terjaga mutlak, sehingga tidak terjadi saturasi abnormal ataupun desaturasi warna.

---

## 3. Desain Arsitektur Kode & Struktur File

Sesuai pola arsitektur proyek `PCDhebat`:

```
PCDhebat/
├── src/
│   └── Metode/
│       ├── AGW_Retinex.py         # Modul algoritma Hibrida NumPy murni
│       ├── agw_retinex_eval.py    # Runner evaluasi 886 citra (CLI, multi-shard, checkpoint)
│       ├── metrics.py             # Modul 9 metrik evaluasi citra bawah air
│       └── niqe_params.npz        # Parameter resmi model NIQE
├── Dataset/
│   ├── manual-890/                # 886 citra berlabel (6 kelas)
│   ├── reference-890/             # 887 citra referensi bersih
│   ├── raw-890/                   # 890 citra degradasi asli (acuan hash MD5)
│   └── hasil/
│       ├── agw_retinex/           # 886 citra hasil PNG
│       ├── metrik_agw_retinex.csv # 886 baris metrik per citra (19 kolom)
│       ├── ringkasan_metrik_agw_retinex.csv # Agregat Mean, Median, Std per kelas
│       ├── grafik_metrik_agw_retinex.png    # Visualisasi grid 3x3 metrik
│       └── contoh_hasil_agw_retinex.png     # Sampel visual Input | Hasil | Reference
└── implementasi_agw_retinex_metrik_evaluasi.md # Dokumen teknis laporan lengkap
```

---

## 4. Protokol Evaluasi 9 Metrik

Evaluasi dilakukan menggunakan `src/Metode/metrics.py` (tanpa pustaka eksternal OpenCV/scikit-image):

### A. 4 Metrik Full-Reference (FR)
1. **MSE (*Mean Squared Error*)** $\downarrow$: Galat kuadrat rata-rata pada skala $0\text{–}255$.
2. **PSNR (*Peak Signal-to-Noise Ratio*)** $\uparrow$: Kualitas rekonstruksi sinyal dalam satuan dB.
3. **SSIM & SSIM-RGB (*Structural Similarity Index*)** $\uparrow$: Kemiripan struktur dan korelasi spasial luminansi & per kanal.
4. **PCQI (*Patch-based Contrast Quality Index*)** $\uparrow$: Kualitas kontras adaptif patch berbasis model visual manusia.

### B. 5 Metrik No-Reference (NR)
5. **UIQM (*Underwater Image Quality Measure*)** $\uparrow$: Kombinasi warna (UICM), ketajaman (UISM), dan kontras (UIConM).
6. **UCIQE (*Underwater Color Image Quality Evaluation*)** $\uparrow$: Keseimbangan kroma, kontras luminansi, dan saturasi pada CIELab.
7. **AG (*Average Gradient*)** $\uparrow$: Kejelasan tepi detail dan tekstur citra.
8. **IE (*Image Shannon Entropy*)** $\uparrow$: Kerapatan kandungan informasi intensitas (skala maks 8 bit).
9. **NIQE (*Natural Image Quality Evaluator*)** $\downarrow$: Tingkat kenaturalan citra terhadap model statistik citra alami bebas degradasi.

---

## 5. Rencana Kerja Eksekusi (Fase 0 s/d Fase 6)

```mermaid
flowchart TD
    F0["Fase 0: Verifikasi Environment & Integritas"] --> F1["Fase 1: Implementasi src/Metode/AGW_Retinex.py"]
    F1 --> F2["Fase 2: Uji Kualitatif 6 Citra Sampel (1/kelas)"]
    F2 --> F3["Fase 3: Runner src/Metode/agw_retinex_eval.py & Smoke Test (25 citra)"]
    F3 --> F4["Fase 4: Evaluasi Penuh 886 Citra (Multi-Shard Parallel)"]
    F4 --> F5["Fase 5: Agregasi Statistik, Grafik & Analisis Komparasi"]
    F5 --> F6["Fase 6: Dokumentasi Lengkap .md"]
```

### Fase 0 — Verifikasi Environment & Integritas
- Pastikan ketersediaan Python 3.12, NumPy, Matplotlib, dan Pillow.
- Pastikan berkas `niqe_params.npz` dan `metrics.py` siap digunakan.

### Fase 1 — Implementasi Modul Algoritma (`src/Metode/AGW_Retinex.py`)
- Buat fungsi pembantu I/O: `load()`, `save()`.
- Implementasikan algoritma terintegrasi:
  - `step_agw()`: Kompensasi kanal $R, B$ dan box-blur lokal adaptif $21 \times 21$.
  - `step_retinex_intensity()`: MSR 3 skala $(\sigma = 15, 80, 250)$ via konvolusi FFT separable 1D.
  - `enhance()`: Mengembalikan `(out, info)` dengan statistik intensitas sebelum dan sesudah.
  - `_self_test()`: Uji mandiri numerik (rentang $[0, 1]$, bentuk dimensi tetap, tidak ada NaN).

### Fase 2 — Uji Kualitatif pada 6 Citra Representatif
- Uji coba pada 1 citra acuan dari tiap kelas degradasi:
  1. `100_img_bluecast.png` (*bluecast*)
  2. `539_img_greencast.png` (*greencast*)
  3. `101_img_hazy.png` (*hazy*)
  4. `755_img_lowlight.png` (*lowlight*)
  5. `10139_img_mixed.png` (*mixed*)
  6. `116_img_mild.png` (*mild*)
- Verifikasi visual: apakah kabut terangkat, kontras bertambah, dan warna tetap stabil tanpa timbul artefak halo/pink.

### Fase 3 — Implementasi Runner Evaluasi (`src/Metode/agw_retinex_eval.py`)
- Buat skrip runner dengan fitur lengkap:
  - Pencocokan MD5 otomatis terhadap `raw-890` (886 pasangan valid).
  - Mekanisme *checkpoint/resume* (melewati baris yang sudah ada).
  - Opsi *multi-shard parallel execution* (`--shards N --shard i --suffix _si` dan `--merge`).
- Jalankan **Smoke Test 25 Citra** (`--limit 25`) untuk memvalidasi penulisan CSV (19 kolom tanpa nilai kosong/NaN).

### Fase 4 — Evaluasi Penuh 886 Citra Dataset UIEB
- Eksekusi evaluasi penuh 886 citra (menggunakan 8 proses shard paralel untuk mempercepat proses).
- Gabungkan berkas CSV pecahan menjadi `Dataset/hasil/metrik_agw_retinex.csv`.
- Simpan 886 citra hasil PNG ke `Dataset/hasil/agw_retinex/`.

### Fase 5 — Agregasi Statistik & Visualisasi Komparatif
- Jalankan skrip runner dengan argumen `--summary`:
  - Hitung Mean, Median, dan Standar Deviasi per kelas degradasi dan agregat `SEMUA` ke `Dataset/hasil/ringkasan_metrik_agw_retinex.csv`.
  - Render grafik grid $3 \times 3$ metrik evaluasi ke `Dataset/hasil/grafik_metrik_agw_retinex.png`.
  - Render montase perbandingan visual (*Input* vs *AGW-Retinex* vs *Reference*) ke `Dataset/hasil/contoh_hasil_agw_retinex.png`.
- Lakukan perbandingan *head-to-head* kuantitatif terhadap metode acuan:
  **SGW** vs **CLAHE** vs **MSRCR** vs **DWT** vs **AGW** vs **ARW-UIE** vs **AGW-Retinex**.

### Fase 6 — Penyusunan Dokumentasi Teknis
- Buat dokumen teknis komprehensif `implementasi_agw_retinex_metrik_evaluasi.md` yang merangkum formulasi matematis, tabel metrik per kelas, temuan kualitatif/kuantitatif, serta analisis mendalam mengenai kekuatan dan keterbatasan metode hibrida ini.

---

## 6. Kriteria Keberhasilan (Acceptance Criteria)

1. **Portabilitas & Performa**:
   - Berjalan murni menggunakan pustaka bawaan dan NumPy tanpa ketergantungan library eksternal vision (no OpenCV / skimage / scipy).
   - Waktu komputasi algoritma cepat ($\le 1.5$ detik per citra pada resolusi HD berkat konvolusi FFT).
2. **Kesesuaian Data & Pasangan**:
   - Tepat 886 pasangan citra `manual-890` $\leftrightarrow$ `reference-890` teridentifikasi 100% via hash MD5 tanpa kegagalan.
3. **Kualitas Metrik Evaluasi**:
   - Nilai PSNR dan SSIM diharapkan lebih tinggi dari MSRCR murni (karena kestabilan penyeimbangan warna dari AGW).
   - Nilai PCQI, AG, dan IE diharapkan meningkat signifikan dibanding AGW murni (karena peningkatan kontras dinamis dari Retinex).
4. **Kelengkapan Output**:
   - `Dataset/hasil/metrik_agw_retinex.csv` terisi lengkap 886 baris tanpa ada kolom kosong, NaN, atau infinite.
   - Tersedia 886 citra hasil PNG, berkas ringkasan statistik CSV, grafik evaluasi PNG, dan montase perbandingan visual.
