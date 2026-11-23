# Plan Implementasi: Discrete Wavelet Transform (DWT) untuk Underwater Image Enhancement + Evaluasi 9 Metrik

Dokumen ini merupakan rencana kerja (blueprint) untuk metode ke-4 pada proyek PCDHebat, melanjutkan riwayat pengerjaan dari:
1. `ekstraksi_fitur_kmeans_labeling_1.md` (Tahap 1: Ekstraksi 5 Fitur + K-Means K=6 + Verifikasi Visual Labeling 890 Citra UIEB)
2. `implementasi_sgw_metrik_evaluasi_2.md` (Metode 1: Standard Gray World / SGW + 9 Metrik Evaluasi)
3. `dokumentasi_teknis_matematis_clahe_hsi_3.md` (Metode 2: CLAHE pada Ruang Warna HSI)
4. `implementasi_msrcr_metrik_evaluasi_4.md` (Metode 3: Multi-Scale Retinex with Color Restoration / MSRCR)

---

## 1. Konteks & Motivasi: Mengapa DWT sebagai Metode ke-4?

Dalam taksonomi pengolahan citra bawah air, ketiga metode sebelumnya beroperasi pada domain berikut:
- **SGW (`_2`)**: Domain spasial global (keseimbangan energi spektral kanal).
- **CLAHE HSI (`_3`)**: Domain spasial lokal (redistribusi intensitas lokal adaptif per ubin).
- **MSRCR (`_4`)**: Domain logaritmik multi-skala spasial (estimasi iluminasi via Gaussian blur berskala besar).

| Metode | Domain | Keunggulan Utama | Kelemahan Utama |
|---|---|---|---|
| SGW | Spasial Global | Cepat, efektif untuk degradasi ringan (*mild*) & *bluecast* | Over-saturation/clipping pada atenuasi merah ekstrem (*mixed*), tidak menambah kontras |
| CLAHE (HSI) | Spasial Lokal (Intensitas) | Kontras lokal sangat kuat (PCQI 0,976), tepi tajam (AG 0,044) | Tidak mengoreksi *color cast* (Hue & Saturation dipertahankan) |
| MSRCR | Logaritmik Multi-skala | Menghilangkan cast kuat, stabil pada *hazy* (PSNR 17,88 dB) | Muncul artefak *halo* di batas kontras tinggi, amplifikasi noise pada area datar/gelap |
| **DWT (Usulan)** | **Frekuensi-Waktu Multi-Resolusi** | **Dekomposisi frekuensi memisahkan iluminasi/kontras ($LL$) dari tepi/noise ($LH, HL, HH$); mampu menajamkan tekstur tanpa halo** | Memerlukan desain filter bank & thresholding adaptif yang cermat agar tidak menimbulkan artefak *ringing* |

Citra bawah air mengalami dua fenomena fisis yang beroperasi pada skala frekuensi berbeda:
1. **Frekuensi Rendah ($LL$)**: Penyerapan selektif cahaya (*selective absorption*) menyebabkan kabut (*haze*), degradasi kontras global, dan *color cast*.
2. **Frekuensi Tinggi ($LH, HL, HH$)**: Hamburan cahaya ke depan (*forward scattering*) mengaburkan detail halus dan tepi objek, sedangkan hamburan ke belakang (*backward scattering*) menghasilkan derau/noise latar belakang.

DWT memisahkan kedua komponen ini secara alami, memungkinkan perlakuan independen:
- Penguatan kontras dan koreksi warna pada sub-band **$LL$**.
- Pengurangan derau (*denoising via wavelet shrinkage*) dan penajaman tepi (*high-frequency boosting*) pada sub-band **$LH, HL, HH$**.

---

## 2. Formulasi Matematis Metode DWT

### 2.1 Dekomposisi 2D DWT
Dekomposisi 2D Discrete Wavelet Transform membagi citra masukan 2D $f(x, y)$ menjadi 4 sub-band menggunakan filter lolos-rendah (*low-pass*) $h$ dan filter lolos-tinggi (*high-pass*) $g$:

$$\begin{aligned}
LL(j, k) &= (f * h * h)(2j, 2k) \quad \text{(Approximation / Frekuensi Rendah)} \\
LH(j, k) &= (f * h * g)(2j, 2k) \quad \text{(Horizontal Details / Tepi Mendatar)} \\
HL(j, k) &= (f * g * h)(2j, 2k) \quad \text{(Vertical Details / Tepi Tegak)} \\
HH(j, k) &= (f * g * g)(2j, 2k) \quad \text{(Diagonal Details / Tekstur & Noise)}
\end{aligned}$$

Untuk implementasi manual NumPy murni tanpa dependensi eksternal, digunakan basis ortogonal standar:
1. **Basis Haar** (Default - stabil, bebas artefak batas, rekonstruksi sempurna eksak):
   $$h = \left[\frac{1}{\sqrt{2}}, \, \frac{1}{\sqrt{2}}\right], \qquad g = \left[\frac{1}{\sqrt{2}}, \, -\frac{1}{\sqrt{2}}\right]$$
2. **Basis Daubechies (db2)** (Opsional - filter 4-tap dengan keteraturan lebih tinggi):
   $$h = \left[\frac{1+\sqrt{3}}{4\sqrt{2}}, \, \frac{3+\sqrt{3}}{4\sqrt{2}}, \, \frac{3-\sqrt{3}}{4\sqrt{2}}, \, \frac{1-\sqrt{3}}{4\sqrt{2}}\right]$$

### 2.2 Pemrosesan Sub-Band Frekuensi Rendah ($LL$)
Sub-band $LL$ merepresentasikan energi dasar, iluminasi, dan struktur makro citra:
1. **Dynamic Range Adjustment / Contrast Enhancement pada $LL$**:
   Untuk mengangkat area gelap tanpa memicu saturasi berlebih, diterapkan penyesuaian kurva kontras berbasis persentil atau adaptif gamma:
   $$LL'(j, k) = \operatorname{clip}\left(\frac{LL(j, k) - LL^{(p)}}{LL^{(100-p)} - LL^{(p)}}, \, 0, \, 1\right)$$
   atau penyeimbangan kanal (*color constancy*) pada level aproksimasi $LL$ untuk masing-masing kanal RGB.

### 2.3 Pemrosesan Sub-Band Frekuensi Tinggi ($LH, HL, HH$)
Sub-band detail mengandung tepi objek bawah air yang teratenuasi sekaligus derau (*scattering noise*):
1. **Wavelet Soft-Thresholding (Denoising)**:
   Estimasi deviasi standar derau menggunakan estimator robust Donoho pada sub-band $HH$:
   $$\hat{\sigma} = \frac{\operatorname{median}(|HH|)}{0.6745}$$
   Ambang batas universal VisuShrink / BayesShrink:
   $$T = \hat{\sigma} \sqrt{2 \ln(M \times N)}$$
   Fungsi soft-thresholding untuk koefisien detail $D \in \{LH, HL, HH\}$:
   $$\eta_T(D) = \operatorname{sgn}(D) \cdot \max(|D| - T, \, 0)$$
2. **High-Frequency Gain Boosting**:
   Setelah derau ditekan di bawah ambang $T$, detail tepi yang relevan diperkuat dengan faktor pengali $\gamma \ge 1.0$:
   $$D'(j, k) = \gamma \cdot \eta_T(D(j, k))$$
   (Default parameter: $\gamma \in [1.2, 1.8]$).

### 2.4 Rekonstruksi Melalui Inverse DWT (IDWT)
Sub-band yang telah dimodifikasi $(LL', LH', HL', HH')$ direkonstruksi kembali ke domain spasial menggunakan filter sintesis konjugat dengan upsampling $\uparrow 2$:
$$f_{\text{enhanced}} = \operatorname{IDWT2}(LL', LH', HL', HH')$$

Nilai akhir dipotong (*clipped*) ke rentang valid $[0, 1]$.

---

## 3. Desain Arsitektur & Struktur File

Sesuai konvensi standar proyek PCDHebat yang telah terbangun:
```
PCDHebat/
├── src/
│   └── Metode/
│       ├── DWT.py               # Modul algoritma DWT murni NumPy
│       ├── dwt_eval.py          # Runner evaluasi 886 citra (CLI, checkpoint, resume)
│       ├── metrics.py           # Modul 9 metrik (pakai ulang yang sudah ada)
│       └── niqe_params.npz      # Parameter resmi model NIQE
├── Dataset/
│   ├── manual-890/              # 886 citra masukan berlabel
│   ├── reference-890/           # 887 citra referensi bersih
│   ├── raw-890/                 # 890 citra degradasi asli (acuan hash MD5)
│   └── hasil/
│       ├── DWT/                 # Folder 886 citra hasil enhancement DWT
│       ├── metrik_dwt.csv       # Metrik per citra (19 kolom)
│       ├── ringkasan_metrik_dwt.csv # Agregat mean, median, std per kelas
│       ├── grafik_metrik_dwt.png    # Visualisasi grid 3x3 metrik
│       └── contoh_hasil_dwt.png     # Sampel visual Input | DWT | Reference
└── implementasi_dwt_metrik_evaluasi_5.md # Dokumen log kerja lengkap tahap 5
```

---

## 4. Tahapan Pengerjaan (Fase 0 s/d Fase 6)

### Fase 0 — Verifikasi Environment & Integritas Basis
- Pastikan lingkungan eksekusi (Python 3.13 / NumPy) siap.
- Verifikasi bahwa seluruh operasi matriks 2D DWT dan IDWT separable dapat dieksekusi dengan NumPy murni tanpa memerlukan paket eksternal `pywt`.
- Validasi sifat *Perfect Reconstruction* pada citra sintetis: galat absolut maksimum $\|f - \operatorname{IDWT}(\operatorname{DWT}(f))\|_\infty < 10^{-12}$.

### Fase 1 — Implementasi Algoritma (`src/Metode/DWT.py`)
- Buat fungsi pembantu:
  - `load(path)`: baca PNG $\rightarrow$ `float64` $[0, 1]$ RGB.
  - `save(path, img)`: simpan array $[0, 1] \rightarrow$ PNG 8-bit.
  - `dwt2(channel, wavelet='haar')`: dekomposisi 1 level menjadi $(LL, (LH, HL, HH))$.
  - `idwt2(coeffs, wavelet='haar')`: rekonstruksi balik.
  - `enhance(img, wavelet='haar', level=1, gain=1.4, clip_pct=1.0)`: alur penuh enhancement citra RGB.
  - `enhance_file(src, dst, ...)`: pembungkus I/O.
  - `_self_test()`: uji mandiri numerik (rekonstruksi sempurna, dimensi, rentang output $[0, 1]$).

### Fase 2 — Uji Kualitatif 6 Citra Representatif (1 per Kelas)
- Uji algoritma pada 6 citra acuan dari masing-masing kelas degradasi:
  1. `100_img_bluecast.png` (*bluecast*)
  2. `539_img_greencast.png` (*greencast*)
  3. `101_img_hazy.png` (*hazy*)
  4. `755_img_lowlight.png` (*lowlight*)
  5. `10139_img_mixed.png` (*mixed*)
  6. `116_img_mild.png` (*mild*)
- Periksa perubahan visual: ketajaman tepi, tingkat kontras, apakah ada artefak halo atau ringing.

### Fase 3 — Implementasi Runner Evaluasi (`src/Metode/dwt_eval.py`)
- Gunakan arsitektur runner yang sama persis dengan `sgw_eval.py`, `clahe_eval.py`, dan `msrcr_eval.py`:
  - Pasangan ground truth dibangun menggunakan `build_pairs()` berbasis hash MD5 ke `raw-890`.
  - Checkpoint/resume otomatis (melewati baris yang sudah terisi di CSV jika terputus).
  - Evaluasi 9 metrik per citra (MSE, PSNR, SSIM, SSIM-RGB, PCQI, UIQM, UCIQE, AG, IE, NIQE) menggunakan `metrics.py`.
  - Opsi CLI lengkap: `--limit`, `--offset`, `--summary`, `--wavelet`, `--gain`, `--level`.
- Jalankan **Smoke Test 25 citra** (`--limit 25`) untuk memverifikasi 19 kolom CSV tanpa nilai kosong (*no NaN/inf*).

### Fase 4 — Analisis Sensitivitas Parameter
- Uji perbandingan parameter kunci:
  - Pengaruh level dekomposisi ($L = 1$ vs $L = 2$).
  - Pengaruh basis wavelet (Haar vs Daubechies/Biorthogonal).
  - Pengaruh pengali detail gain frekuensi tinggi ($\gamma = 1.0, 1.4, 1.8$).
  - Catat bukti numerik perbandingan pada sampel citra uji sebelum menjalankan run penuh.

### Fase 5 — Evaluasi Penuh 886 Citra & Agregasi Statistik
- Eksekusi penuh 886 citra dataset UIEB (`manual-890`):
  - Hasilkan 886 citra hasil di `Dataset/hasil/DWT/`.
  - Catat seluruh metrik ke `Dataset/hasil/metrik_dwt.csv`.
- Jalankan agregasi dengan argumen `--summary`:
  - Hitung Mean, Median, dan Standar Deviasi per kelas degradasi dan keseluruhan `SEMUA` ke `Dataset/hasil/ringkasan_metrik_dwt.csv`.
  - Render grafik batang $3 \times 3$ per metrik ke `Dataset/hasil/grafik_metrik_dwt.png`.
  - Render montase perbandingan visual 6 kelas ke `Dataset/hasil/contoh_hasil_dwt.png`.

### Fase 6 — Analisis Komparasi Head-to-Head 4 Metode & Dokumentasi
- Lakukan perbandingan kuantitatif head-to-head 4 metode pada 886 citra yang sama persis:
  - **SGW vs CLAHE vs MSRCR vs DWT**.
  - Tabel perbandingan metrik per kelas degradasi (PSNR, SSIM, PCQI, UIQM, UCIQE, AG, IE, NIQE).
  - Persentase kemenangan *head-to-head* per citra.
- Susun dokumen log pengerjaan lengkap: `implementasi_dwt_metrik_evaluasi_5.md` mengikuti struktur ketat dokumen `_2`, `_3`, dan `_4`.

---

## 5. Kriteria Keberhasilan (Acceptance Criteria)

1. **Portabilitas & Integritas Kode**:
   - `src/Metode/DWT.py` berjalan mandiri dengan NumPy murni tanpa galat dependensi.
   - Rekonstruksi IDWT(DWT(I)) pada citra sintetis memiliki galat absolut $< 10^{-12}$.
2. **Kesesuaian Dataset & Pairing**:
   - Tepat 886 pasangan citra `manual-890` $\leftrightarrow$ `reference-890` teridentifikasi 100% via MD5 pairing tanpa fallback.
3. **Kelengkapan Evaluasi**:
   - `Dataset/hasil/metrik_dwt.csv` terisi tepat 886 baris tanpa ada kolom kosong, NaN, atau inf.
   - 9 metrik (4 FR + 5 NR) terhitung lengkap dan konsisten.
   - 886 citra hasil PNG tersimpan rapi di `Dataset/hasil/DWT/`.
4. **Dokumentasi & Visualisasi**:
   - Terbit dokumen log komprehensif `implementasi_dwt_metrik_evaluasi_5.md`.
   - Tersedia tabel perbandingan 4 metode (SGW vs CLAHE vs MSRCR vs DWT) yang siap dimasukkan ke paper/laporan proyek.
