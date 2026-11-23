# Dokumentasi Implementasi, Langkah Matematis, dan Evaluasi Metode Hibrida ARW-UIE

Dokumen ini merangkum seluruh tahapan teknis yang dieksekusi oleh modul `ARW_UIE.py` dan skrip evaluasi `arw_uie_eval.py`, lengkap dengan formulasi matematis untuk empat tahapan utama metode hibrida (**Adaptive Gray World**, **Multi-Scale Retinex**, **2D Haar DWT Denoising & Sharpening**, serta **Multi-Scale Pyramidal Fusion**) dan **9 metrik evaluasi citra bawah air**.

## 1. Ringkasan Eksekusi & Artefak yang Dihasilkan

Ketika `python src/Metode/arw_uie_eval.py` (dan `--summary`) dijalankan pada dataset UIEB (`manual-890`), sistem mengeksekusi lima tahapan berurutan:

1. **Pencocokan Pasangan Citra (*Ground-Truth Pairing*)**

   * Setiap citra terdegradasi pada `Dataset/manual-890/` dicocokkan dengan citra bersih pada `Dataset/reference-890/reference-890/` menggunakan hash **MD5** melalui indeks `Dataset/raw-890/` (dengan mekanisme *fallback* berbasis nama file dan tabel *override* untuk ID `529 -> 539.png` dan `755 -> 756.png`).

   * Peta pasangan disimpan ke `Dataset/hasil/pasangan_manual_reference.csv`.

2. **Enhancement Hibrida Multi-Domain ARW-UIE (`ARW_UIE.py`)**

   * Citra masukan dibaca dan dinormalisasi ke rentang kontinu $[0, 1]$, kemudian diproses melalui arsitektur dua cabang yang digabungkan kembali:

     * **Cabang 1 (Domain Warna):** *Adaptive Gray World (AGW)* menetralkan dominasi warna biru/hijau (*color cast*) dan mengompensasi atenuasi kanal merah serta biru.

     * **Cabang 2 (Domain Iluminasi & Frekuensi):** Kanal intensitas hasil AGW diratakan pencahayaannya dengan *Multi-Scale Retinex (MSR)*, dibersihkan derau frekuensi tingginya serta dipertajam dengan *2D Haar DWT*, lalu direkonstruksi ke ruang RGB.

     * **Peleburan Akhir:** Kedua cabang digabungkan menggunakan *Multi-Scale Pyramidal Fusion* berbasis peta bobot saturasi dan kontras tepi.

   * Citra hasil disimpan dalam format PNG 8-bit ke `Dataset/hasil/ARW_UIE/<nama_file>.png`.

3. **Evaluasi Kuantitatif 9 Metrik (`metrics.py`)**

   * Setiap citra hasil dibandingkan terhadap citra referensi menggunakan **4 metrik Full-Reference** (`MSE`, `PSNR`, `SSIM`, `PCQI`) serta dinilai kualitas persepsinya secara mandiri menggunakan **5 metrik No-Reference** (`UIQM`, `UCIQE`, `AG`, `IE`, `NIQE`).

   * Hasil per citra beserta statistik perubahan intensitas dicatat secara inkremental (*checkpoint/resume*) ke `Dataset/hasil/metrik_arw_uie.csv`.

4. **Agregasi Statistik per Kelas Degradasi (`--summary`)**

   * Seluruh skor dikelompokkan berdasarkan label degradasi (`greencast`, `bluecast`, `hazy`, `lowlight`, `mixed`, `mild`, serta agregat keseluruhan `SEMUA`) untuk menghitung nilai **Mean**, **Median**, dan **Standar Deviasi**, lalu disimpan ke `Dataset/hasil/ringkasan_metrik_arw_uie.csv`.

5. **Visualisasi Grafik & Perbandingan Sampel**

   * Dihasilkan grafik batang $3 \times 3$ dengan *error bar* ($\pm 1\sigma$) dan garis acuan rata-rata keseluruhan pada `Dataset/hasil/grafik_metrik_arw_uie.png`, serta grid perbandingan visual (*Input* vs *ARW-UIE* vs *Reference*) per kelas pada `Dataset/hasil/contoh_hasil_arw_uie.png`.

## 2. Langkah Matematis Metode Hibrida ARW-UIE

### Tahap 0: Normalisasi Citra Masukan

Citra RGB 8-bit $I_{\text{uint8}}(x, y, c) \in \{0, 1, \dots, 255\}$ untuk kanal $c \in \{R, G, B\}$ dinormalisasi ke domain floating-point $[0, 1]$:

$$
R = \frac{I_{\text{uint8}}(x, y, R)}{255}, \quad G = \frac{I_{\text{uint8}}(x, y, G)}{255}, \quad B = \frac{I_{\text{uint8}}(x, y, B)}{255}
$$

dengan konstanta pengaman numerik $\epsilon = 10^{-6}$.

### Tahap 1: Adaptive Gray World (AGW) — Domain Warna

Tahap ini memperbaiki pergeseran warna (*color cast*) sekaligus memulihkan kanal merah dan biru yang teredam kuat di bawah air dengan memanfaatkan kanal hijau sebagai referensi:

1. **Kompensasi Atenuasi Kanal** $R$ **dan** $B$**:**
   Dengan rata-rata intensitas global tiap kanal $\bar{R}, \bar{G}, \bar{B}$ dan faktor kompensasi $\alpha_{rb} = 1.0$:

   $$
   R_{\text{comp}}(x, y) = \operatorname{clip}\Big(R(x, y) + \alpha_{rb}(\bar{G} - \bar{R})\big(1 - R(x, y)\big)G(x, y), \, 0, \, 1\Big)
   $$

   $$
   B_{\text{comp}}(x, y) = \operatorname{clip}\Big(B(x, y) + \alpha_{rb}(\bar{G} - \bar{B})\big(1 - B(x, y)\big)G(x, y), \, 0, \, 1\Big)
   $$

2. **Rata-Rata Global dan Lokal (*Sliding Box Blur*):**
   Untuk setiap kanal terkoreksi $c \in \{R_{\text{comp}}, G, B_{\text{comp}}\}$, dihitung rata-rata global $\mu_{\text{glob}, c}$ serta rata-rata lokal $\mu_{\text{loc}, c}(x, y)$ pada jendela persegi berjari-jari $r = 10$ (ukuran $(2r+1) \times (2r+1) = 21 \times 21$) menggunakan *Integral Image*:

   $$
   \mu_{\text{loc}, c}(x, y) = \frac{1}{(2r + 1)^2} \sum_{u=-r}^{r} \sum_{v=-r}^{r} I_c(x + u, y + v)
   $$

3. **Penyeimbangan Adaptif Global–Lokal:**
   Dengan bobot pencampuran $\alpha = 0.75$:

   $$
   \theta_c(x, y) = \alpha\,\mu_{\text{glob}, c} + (1 - \alpha)\,\mu_{\text{loc}, c}(x, y)
   $$

   $$
   m(x, y) = \frac{\theta_R(x, y) + \theta_G(x, y) + \theta_B(x, y)}{3}
   $$

   $$
   I_{\text{AGW}, c}(x, y) = \operatorname{clip}\left(I_c(x, y) \cdot \frac{m(x, y)}{\theta_c(x, y) + \epsilon}, \, 0, \, 1\right)
   $$

   Keluaran $I_{\text{AGW}}$ disimpan sebagai **Citra Cabang 1** (representasi warna netral).

### Tahap 2: Multi-Scale Retinex (MSR) — Domain Iluminasi

Dari citra $I_{\text{AGW}}$, diekstraksi kanal intensitas rata-rata:

$$
I(x, y) = \frac{I_{\text{AGW}, R}(x, y) + I_{\text{AGW}, G}(x, y) + I_{\text{AGW}, B}(x, y)}{3}
$$

Untuk mengangkat area gelap tanpa menimbulkan halo ekstrem, diterapkan *Multi-Scale Retinex* dengan $K = 3$ skala Gaussian ($\sigma_k \in \{15, 80, 250\}$) dan bobot seragam $w_k = \frac{1}{3}$:

1. **Single-Scale Retinex (SSR) per Skala:**

   $$
   \text{SSR}_k(x, y) = \ln\big(I(x, y) + \epsilon\big) - \ln\big((I * G_{\sigma_k})(x, y) + \epsilon\big)
   $$

   dengan kernel Gaussian 2D terpisah (*separable*):

   $$
   G_{\sigma_k}(u) = \frac{\exp\left(-\frac{u^2}{2\sigma_k^2}\right)}{\sum_{j=-r_k}^{r_k} \exp\left(-\frac{j^2}{2\sigma_k^2}\right)}, \quad r_k = \max(1, \lfloor 3\sigma_k + 0.5 \rfloor)
   $$

2. **Agregasi & Normalisasi Min–Max:**

   $$
   \text{MSR}(x, y) = \sum_{k=1}^{3} \frac{1}{3}\,\text{SSR}_k(x, y)
   $$

   $$
   I_{\text{MSR}}(x, y) = \frac{\text{MSR}(x, y) - \min(\text{MSR})}{\max(\text{MSR}) - \min(\text{MSR}) + \epsilon}
   $$

### Tahap 3: 2D Haar DWT Denoising & Sharpening — Domain Frekuensi

Proses Retinex cenderung memperkuat derau (*noise*) pada area gelap. Oleh karena itu, $I_{\text{MSR}}$ didekomposisi ke domain frekuensi menggunakan **2D Haar Discrete Wavelet Transform (DWT)** satu tingkat pada blok piksel $2 \times 2$:

1. **Dekomposisi Sub-Band (**$LL, LH, HL, HH$**):**
   Untuk setiap blok $2 \times 2$ dengan elemen $a = I_{\text{MSR}}(2y, 2x)$, $b = I_{\text{MSR}}(2y, 2x+1)$, $c = I_{\text{MSR}}(2y+1, 2x)$, dan $d = I_{\text{MSR}}(2y+1, 2x+1)$:

   $$
   LL = \frac{a + b + c + d}{2}, \quad LH = \frac{a + b - c - d}{2}, \quad HL = \frac{a - b + c - d}{2}, \quad HH = \frac{a - b - c + d}{2}
   $$

2. **Denoising Sub-Band Frekuensi Tinggi (*Donoho Soft-Thresholding*):**
   Tingkat derau $\hat{\sigma}_{\text{noise}}$ diestimasi dari median absolut sub-band diagonal $HH$, lalu diterapkan *soft-thresholding* dengan faktor penguatan detail $g_{\text{high}} = 1.4$:

   $$
   \hat{\sigma}_{\text{noise}} = \frac{\operatorname{median}(\vert{}HH\vert{})}{0.6745}, \quad T = \hat{\sigma}_{\text{noise}} \sqrt{2 \ln(N_{HH} + 10^{-8})}
   $$

   $$
   W_{\text{clean}} = g_{\text{high}} \cdot \operatorname{sign}(W)\,\max(\vert{}W\vert{} - T, \, 0), \quad \forall W \in \{LH, HL, HH\}
   $$

3. **Penajaman Sub-Band Aproksimasi (**$LL$**) dengan *Unsharp Masking*:**
   Dengan $\sigma_{\text{blur}} = 1.0$ dan faktor ketajaman $s = 0.5$:

   $$
   LL_{\text{enh}} = LL + s\,\big(LL - (LL * G_{1.0})\big)
   $$

4. **Rekonstruksi Inverse DWT (IDWT) & Pemulihan Warna Cabang 2:**

   $$
   a' = \frac{LL_{\text{enh}} + LH_{\text{clean}} + HL_{\text{clean}} + HH_{\text{clean}}}{2}, \quad b' = \frac{LL_{\text{enh}} + LH_{\text{clean}} - HL_{\text{clean}} - HH_{\text{clean}}}{2}
   $$

   $$
   c' = \frac{LL_{\text{enh}} - LH_{\text{clean}} + HL_{\text{clean}} - HH_{\text{clean}}}{2}, \quad d' = \frac{LL_{\text{enh}} - LH_{\text{clean}} - HL_{\text{clean}} + HH_{\text{clean}}}{2}
   $$

   Intensitas hasil rekonstruksi $I_{\text{DWT}} \in [0, 1]$ digunakan untuk menskalakan kembali warna hasil AGW membentuk **Citra Cabang 2** ($I_{\text{enh}}$):

   $$
   I_{\text{enh}, c}(x, y) = \operatorname{clip}\left(I_{\text{AGW}, c}(x, y) \cdot \frac{I_{\text{DWT}}(x, y)}{I(x, y) + \epsilon}, \, 0, \, 1\right)
   $$

### Tahap 4: Multi-Scale Pyramidal Fusion

Untuk menyatukan keseimbangan warna alami dari $I_1 = I_{\text{AGW}}$ dan ketajaman kontras lokal dari $I_2 = I_{\text{enh}}$ tanpa sambungan (*seam*), digunakan peleburan piramida Laplacian–Gaussian sebanyak $L = 3$ tingkat:

1. **Peta Bobot Kualitas (*Weight Maps*):**
   Untuk setiap citra cabang $k \in \{1, 2\}$ dengan rata-rata luminansi $\bar{I}_k = \frac{R_k + G_k + B_k}{3}$, bobot piksel gabungan ditentukan dari **deviasi saturasi** ($W_{\text{sat}, k}$) dan **kontras tepi Laplace** ($W_{\text{con}, k}$):

   $$
   W_{\text{sat}, k} = \sqrt{\frac{(R_k - \bar{I}_k)^2 + (G_k - \bar{I}_k)^2 + (B_k - \bar{I}_k)^2}{3}}
   $$

   $$
   W_{\text{con}, k} = \left\vert{} \bar{I}_k * \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix} \right\vert{}
   $$

   $$
   W_k = W_{\text{sat}, k} + W_{\text{con}, k} + \epsilon, \quad \widetilde{W}_k = \frac{W_k}{W_1 + W_2}
   $$

2. **Dekomposisi Piramida & Peleburan per Tingkat (**$l = 0, 1, 2$**):**

   * Piramida Gaussian bobot dibentuk melalui *downsampling* spasial faktor 2: $\mathcal{G}_l\{\widetilde{W}_k\} = \downarrow_2(\mathcal{G}_{l-1}\{\widetilde{W}_k\})$.

   * Piramida Laplacian citra dibentuk dari selisih citra tingkat-$l$ terhadap hasil *upsampling* tingkat berikutnya:

     $$
     \mathcal{L}_l\{I_k\} = \mathcal{G}_l\{I_k\} - \uparrow_2\big(\mathcal{G}_{l+1}\{I_k\}\big)
     $$

   * Pita frekuensi tiap tingkat dilebur secara terbobot:

     $$
     \mathcal{F}_l = \mathcal{G}_l\{\widetilde{W}_1\} \odot \mathcal{L}_l\{I_1\} + \mathcal{G}_l\{\widetilde{W}_2\} \odot \mathcal{L}_l\{I_2\}
     $$

3. **Rekonstruksi Citra Akhir:**
   Dimulai dari tingkat terkasar $l = L - 1$ hingga resolusi penuh $l = 0$:

   $$
   R_{L-1} = \mathcal{F}_{L-1}, \quad R_l = \uparrow_2(R_{l+1}) + \mathcal{F}_l \quad (l = L-2, \dots, 0)
   $$

   $$
   I_{\text{out}}(x, y) = \operatorname{clip}\big(R_0(x, y), \, 0, \, 1\big)
   $$

## 3. Formulasi Matematis 9 Metrik Evaluasi (`metrics.py`)

### A. Metrik Full-Reference (Membandingkan Citra Hasil $Y$ dengan Referensi $X$)

1. **MSE (*Mean Squared Error*)** — *lebih kecil lebih baik* (skala $0\text{–}255$):

   $$
   \text{MSE} = \frac{1}{3 H_{\text{img}} W} \sum_{c \in \{R,G,B\}} \sum_{y=1}^{H_{\text{img}}} \sum_{x=1}^{W} \left(255 X(x, y, c) - 255 Y(x, y, c)\right)^2
   $$

2. **PSNR (*Peak Signal-to-Noise Ratio*)** — *lebih besar lebih baik* (satuan $\text{dB}$):

   $$
   \text{PSNR} = 10 \log_{10}\left(\frac{255^2}{\text{MSE}}\right)
   $$

3. **SSIM (*Structural Similarity Index*, Wang et al., 2004)** — *mendekati* $1$ *lebih baik*:
   Dihitung pada kanal luminansi BT.601 ($L = 0.299R + 0.587G + 0.114B$) skala $0\text{–}255$ menggunakan jendela Gaussian $11 \times 11$ ($\sigma = 1.5$):

   $$
   \text{SSIM}(x, y) = \frac{(2\mu_x \mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
   $$

   dengan $C_1 = (0.01 \times 255)^2$ dan $C_2 = (0.03 \times 255)^2$.

4. **PCQI (*Patch-based Contrast Quality Index*, Wang et al., 2015)** — *lebih besar lebih baik*:

   $$
   \text{PCQI}(x, y) = q_c(x, y) \cdot q_s(x, y) \cdot q_i(x, y)
   $$

   dengan komponen perubahan kontras $q_c$, kemiripan struktur $q_s$, dan distorsi intensitas rata-rata $q_i$ ($C = 3.0$, $L = 256.0$):

   $$
   q_c = \frac{4}{\pi} \arctan\left(\frac{\sigma_{xy} + C}{\sigma_x^2 + C}\right), \quad q_s = \frac{\sigma_{xy} + C}{\sigma_x \sigma_y + C}, \quad q_i = \exp\left(-\frac{\vert{}\mu_x - \mu_y\vert{}}{L}\right)
   $$

### B. Metrik No-Reference (Menilai Kualitas Citra Hasil Enhancement Secara Mandiri)

5. **UIQM (*Underwater Image Quality Measure*, Panetta et al., 2016)** — *lebih besar lebih baik*:

   $$
   \text{UIQM} = c_1 \cdot \text{UICM} + c_2 \cdot \text{UISM} + c_3 \cdot \text{UIConM}
   $$

   dengan bobot $c_1 = 0.0282$, $c_2 = 0.2953$, dan $c_3 = 3.5753$:

   * **UICM** (*Colorfulness*): dihitung dari komponen oponen warna $RG = R - G$ dan $YB = \frac{R+G}{2} - B$ menggunakan *alpha-trimmed mean* ($\alpha = 0.1$).

   * **UISM** (*Sharpness*): rata-rata terbobot ($0.299R + 0.587G + 0.114B$) dari ukuran EME (*Enhancement Measure Estimation*) pada peta tepi Sobel tiap kanal.

   * **UIConM** (*Contrast*): ukuran kontras Michelson logaritmik pada blok non-overlap $8 \times 8$.

6. **UCIQE (*Underwater Color Image Quality Evaluation*, Yang & Sowmya, 2015)** — *lebih besar lebih baik*:
   Dihitung pada ruang warna CIELab ($D65$):

   $$
   \text{UCIQE} = c_1 \cdot \sigma_c + c_2 \cdot \text{con}_l + c_3 \cdot \mu_s
   $$

   dengan $c_1 = 0.4680$, $c_2 = 0.2745$, $c_3 = 0.2576$, di mana $\sigma_c$ adalah standar deviasi kroma ($C_{ab} = \sqrt{a^2 + b^2}/100$), $\text{con}_l$ adalah selisih rata-rata $1\%$ piksel luminansi tertinggi dan terendah, serta $\mu_s$ adalah rata-rata saturasi ($C_{ab}/L$).

7. **AG (*Average Gradient*)** — *lebih besar berarti tepi/detail lebih tajam*:

   $$
   \text{AG} = \frac{1}{(H_{\text{img}}-1)(W-1)} \sum_{y=1}^{H_{\text{img}}-1} \sum_{x=1}^{W-1} \sqrt{\frac{\left(g(x,y) - g(x, y+1)\right)^2 + \left(g(x,y) - g(x+1, y)\right)^2}{2}}
   $$

   di mana $g(x, y) \in [0, 1]$ adalah citra grayscale luminansi.

8. **IE (*Image Entropy*)** — *lebih besar berarti kekayaan informasi intensitas lebih tinggi* (maksimum $8$ bit):

   $$
   \text{IE} = -\sum_{k=0}^{255} p(k) \log_2 p(k)
   $$

   dengan $p(k)$ adalah probabilitas kemunculan intensitas pada bin ke-$k$.

9. **NIQE (*Natural Image Quality Evaluator*, Mittal et al., 2013)** — *lebih kecil lebih baik*:
   Menghitung jarak Mahalanobis yang dimodifikasi antara distribusi statistik koefisien *Mean Subtracted Contrast Normalized* (MSCN) dua skala citra terhadap model statistik citra alami (*pristine*):

   $$
   \hat{I}(x, y) = \frac{Y_{601}(x, y) - \mu(x, y)}{\sigma(x, y) + 1}
   $$

   $$
   \text{NIQE} = \sqrt{(\boldsymbol{\mu}_p - \boldsymbol{\mu}_d)^T \left(\frac{\boldsymbol{\Sigma}_p + \boldsymbol{\Sigma}_d}{2}\right)^{-1} (\boldsymbol{\mu}_p - \boldsymbol{\mu}_d)}
   $$

   dengan $(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ berasal dari parameter model *pristine* (`niqe_params.npz`) dan $(\boldsymbol{\mu}_d, \boldsymbol{\Sigma}_d)$ dari estimasi *Asymmetric Generalized Gaussian Distribution* (AGGD) pada citra hasil enhancement.