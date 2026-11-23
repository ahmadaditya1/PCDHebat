# Dokumentasi Implementasi, Langkah Matematis, dan Evaluasi Metode CLAHE (Ruang Warna HSI)

Dokumen ini merangkum seluruh tahapan teknis yang dieksekusi oleh modul `CLAHE.py` dan skrip evaluasi `clahe_eval.py`, lengkap dengan formulasi matematis untuk konversi ruang warna **RGB $\leftrightarrow$ HSI**, **Contrast Limited Adaptive Histogram Equalization (CLAHE)**, serta **9 metrik evaluasi citra bawah air**.

---

## 1. Ringkasan Eksekusi & Artefak yang Dihasilkan

Ketika `python src/Metode/clahe_eval.py` (dan `--summary`) dijalankan pada dataset UIEB (`manual-890`), sistem mengeksekusi lima tahapan berurutan:

1. **Pencocokan Pasangan Citra (*Ground-Truth Pairing*)**
   - Setiap citra terdegradasi pada `Dataset/manual-890/` dicocokkan dengan citra bersih pada `Dataset/reference-890/reference-890/` menggunakan hash **MD5** melalui indeks `Dataset/raw-890/` (dengan mekanisme *fallback* berbasis nama file dan tabel *override* untuk ID `529 -> 539.png` dan `755 -> 756.png`).
   - Peta pasangan disimpan ke `Dataset/hasil/pasangan_manual_reference.csv`.
2. **Enhancement Berbasis CLAHE pada Ruang Warna HSI (`CLAHE.py`)**
   - Citra masukan dibaca dan dinormalisasi ke rentang kontinu $[0, 1]$, dikonversi ke ruang warna **HSI** (*Hue, Saturation, Intensity*), lalu peningkatan kontras lokal diterapkan **hanya pada kanal Intensitas ($I$)** agar informasi warna (*Hue*) dan kejenuhan (*Saturation*) asli tidak terdistorsi.
   - Citra hasil rekonstruksi RGB disimpan dalam format PNG 8-bit ke `Dataset/hasil/CLAHE/<nama_file>.png`.
3. **Evaluasi Kuantitatif 9 Metrik (`metrics.py`)**
   - Setiap citra hasil dibandingkan terhadap citra referensi menggunakan **4 metrik Full-Reference** (`MSE`, `PSNR`, `SSIM`, `PCQI`) serta dinilai kualitas persepsinya secara mandiri menggunakan **5 metrik No-Reference** (`UIQM`, `UCIQE`, `AG`, `IE`, `NIQE`).
   - Hasil per citra beserta statistik perubahan intensitas dicatat secara inkremental (*checkpoint/resume*) ke `Dataset/hasil/metrik_clahe.csv`.
4. **Agregasi Statistik per Kelas Degradasi (`--summary`)**
   - Seluruh skor dikelompokkan berdasarkan label degradasi (`greencast`, `bluecast`, `hazy`, `lowlight`, `mixed`, `mild`, serta agregat keseluruhan `SEMUA`) untuk menghitung nilai **Mean**, **Median**, dan **Standar Deviasi**, lalu disimpan ke `Dataset/hasil/ringkasan_metrik_clahe.csv`.
5. **Visualisasi Grafik Perbandingan**
   - Dihasilkan grafik batang $3 \times 3$ dengan *error bar* ($\pm 1\sigma$) dan garis acuan rata-rata keseluruhan pada `Dataset/hasil/grafik_metrik_clahe.png`.

---

## 2. Langkah Matematis Metode CLAHE pada Ruang Warna HSI

### Tahap 1: Normalisasi Citra Masukan
Citra RGB 8-bit $I_{\text{uint8}}(x, y, c) \in \{0, 1, \dots, 255\}$ untuk kanal $c \in \{R, G, B\}$ dinormalisasi ke domain floating-point $[0, 1]$:

$$R = \frac{I_{\text{uint8}}(x, y, R)}{255}, \quad G = \frac{I_{\text{uint8}}(x, y, G)}{255}, \quad B = \frac{I_{\text{uint8}}(x, y, B)}{255}$$

---

### Tahap 2: Transformasi Maju Ruang Warna ($\text{RGB} \rightarrow \text{HSI}$)
Mengacu pada model geometri ruang warna HSI (Xue et al., 2024; Wong et al., 2019), setiap piksel $(R, G, B)$ dipetakan menjadi komponen Intensitas ($I$), Saturasi ($S$), dan Hue ($H$):

1. **Kanal Intensitas ($I \in [0, 1]$):**
   $$I = \frac{R + G + B}{3}$$

2. **Kanal Saturasi ($S \in [0, 1]$):**
   $$S = \begin{cases} 0, & \text{jika } R + G + B = 0 \\ 1 - \dfrac{3}{R + G + B + \epsilon} \min(R, G, B), & \text{jika } R + G + B > 0 \end{cases}$$
   dengan $\epsilon = 10^{-8}$ untuk mencegah pembagian dengan nol.

3. **Kanal Hue ($H \in [0, 2\pi]$):**
   $$\theta = \arccos\left( \operatorname{clip}\left( \frac{\frac{1}{2}[(R - G) + (R - B)]}{\sqrt{(R - G)^2 + (R - B)(G - B)} + \epsilon}, \, -1, \, 1 \right) \right)$$
   $$H = \begin{cases} \theta, & \text{jika } B \le G \\ 2\pi - \theta, & \text{jika } B > G \end{cases}$$

---

### Tahap 3: Kuantisasi Kanal Intensitas & Pembagian Grid Ubin (*Tiling*)
Kanal intensitas $I$ dikuantisasi ke $L = 256$ tingkat keabuan diskrit $I_q(x, y) \in \{0, 1, \dots, 255\}$:

$$I_q(x, y) = \operatorname{clip}\left(\lfloor 255 \cdot I(x, y) + 0.5 \rfloor, \, 0, \, 255\right)$$

Citra berukuran $W \times H_{\text{img}}$ dibagi menjadi grid sebanyak $M_y \times M_x$ ubin (*tiles*) lokal (default $8 \times 8$), dengan dimensi setiap ubin:

$$\Delta y = \frac{H_{\text{img}}}{M_y}, \quad \Delta x = \frac{W}{M_x}$$

Untuk ubin ke-$(t_y, t_x)$, batas indeks pikselnya didefinisikan sebagai $[y_{\text{start}}, y_{\text{end}}) \times [x_{\text{start}}, x_{\text{end}})$ dengan jumlah piksel $N_{\text{tile}} = (y_{\text{end}} - y_{\text{start}})(x_{\text{end}} - x_{\text{start}})$.

---

### Tahap 4: Histogram Clipping & Redistribusi Kelebihan Piksel (*Excess Distribution*)
Pada setiap ubin $(t_y, t_x)$, dihitung histogram kemunculan intensitas $h_{t_y, t_x}(k)$ untuk setiap bin $k \in \{0, 1, \dots, 255\}$.

1. **Batas Pemotongan (*Clip Limit*):**
   Dengan faktor pemotongan $\beta = 2.5$ (`clip_limit`), jumlah maksimum piksel yang diizinkan per bin adalah:
   $$C_{\text{clip}} = \max\left(1, \, \left\lfloor \beta \cdot \frac{N_{\text{tile}}}{L} \right\rfloor\right)$$

2. **Pemotongan Histogram & Total Kelebihan (*Excess*):**
   $$E = \sum_{k=0}^{L-1} \max\left(h_{t_y, t_x}(k) - C_{\text{clip}}, \, 0\right)$$
   $$h' _{t_y, t_x}(k) = \min\left(h_{t_y, t_x}(k), \, C_{\text{clip}}\right)$$

3. **Redistribusi Merata ke Seluruh Bin:**
   Piksel berlebih $E$ dibagi merata ke seluruh $L = 256$ bin:
   $$b_{\text{bonus}} = \left\lfloor \frac{E}{L} \right\rfloor, \quad r_{\text{sisa}} = E \bmod L$$
   $$\tilde{h}_{t_y, t_x}(k) = h'_{t_y, t_x}(k) + b_{\text{bonus}} + \mathbb{I}(k < r_{\text{sisa}})$$
   di mana $\mathbb{I}(\cdot)$ adalah fungsi indikator bernilai $1$ jika kondisi terpenuhi dan $0$ jika tidak.

---

### Tahap 5: Perhitungan Clipped Cumulative Distribution Function (CDF)
Dari histogram terdistribusi $\tilde{h}_{t_y, t_x}(k)$, dibentuk fungsi distribusi kumulatif (*CDF*) yang dinormalisasi ke rentang $[0, 255]$:

$$\text{CDF}_{t_y, t_x}(k) = \frac{\sum_{j=0}^{k} \tilde{h}_{t_y, t_x}(j)}{\sum_{j=0}^{L-1} \tilde{h}_{t_y, t_x}(j)} \times 255$$

---

### Tahap 6: Interpolasi Bilinear 4-Ubin Tetangga
Untuk menghilangkan efek kotak (*blocking artifacts*) pada batas antar ubin, intensitas keluaran setiap piksel $(x, y)$ dengan nilai $v = I_q(x, y)$ dihitung melalui interpolasi bilinear terhadap titik pusat 4 ubin terdekat:

1. **Koordinat Ubin Kontinu & Bobot Fraksional:**
   $$u_y = \frac{y - \Delta y / 2}{\Delta y}, \quad t_{y0} = \operatorname{clip}(\lfloor u_y \rfloor, \, 0, \, M_y - 1), \quad t_{y1} = \operatorname{clip}(\lfloor u_y \rfloor + 1, \, 0, \, M_y - 1), \quad f_y = u_y - \lfloor u_y \rfloor$$
   $$u_x = \frac{x - \Delta x / 2}{\Delta x}, \quad t_{x0} = \operatorname{clip}(\lfloor u_x \rfloor, \, 0, \, M_x - 1), \quad t_{x1} = \operatorname{clip}(\lfloor u_x \rfloor + 1, \, 0, \, M_x - 1), \quad f_x = u_x - \lfloor u_x \rfloor$$

2. **Interpolasi Dua Tahap (Horizontal lalu Vertikal):**
   $$C_{\text{top}} = (1 - f_x)\,\text{CDF}_{t_{y0}, t_{x0}}(v) + f_x\,\text{CDF}_{t_{y0}, t_{x1}}(v)$$
   $$C_{\text{bottom}} = (1 - f_x)\,\text{CDF}_{t_{y1}, t_{x0}}(v) + f_x\,\text{CDF}_{t_{y1}, t_{x1}}(v)$$
   $$I_{\text{out}}(x, y) = \frac{\operatorname{clip}\left(\lfloor (1 - f_y)\,C_{\text{top}} + f_y\,C_{\text{bottom}} + 0.5 \rfloor, \, 0, \, 255\right)}{255}$$

---

### Tahap 7: Transformasi Balik Ruang Warna ($\text{HSI} \rightarrow \text{RGB}$)
Kanal intensitas lama $I$ digantikan oleh $I_{\text{out}}$, sementara $H$ dan $S$ dipertahankan. Rekonstruksi kembali ke $(R', G', B')$ dibagi menjadi 3 sektor sudut Hue:

- **Sektor 1: $0 \le H < \frac{2\pi}{3}$ (Sektor Merah–Hijau)**
  $$B' = I_{\text{out}}(1 - S)$$
  $$R' = I_{\text{out}}\left(1 + \frac{S \cos(H)}{\cos(\frac{\pi}{3} - H) + \epsilon}\right)$$
  $$G' = 3 I_{\text{out}} - (R' + B')$$

- **Sektor 2: $\frac{2\pi}{3} \le H < \frac{4\pi}{3}$ (Sektor Hijau–Biru)**, dengan $H_2 = H - \frac{2\pi}{3}$
  $$R' = I_{\text{out}}(1 - S)$$
  $$G' = I_{\text{out}}\left(1 + \frac{S \cos(H_2)}{\cos(\frac{\pi}{3} - H_2) + \epsilon}\right)$$
  $$B' = 3 I_{\text{out}} - (R' + G')$$

- **Sektor 3: $\frac{4\pi}{3} \le H \le 2\pi$ (Sektor Biru–Merah)**, dengan $H_3 = H - \frac{4\pi}{3}$
  $$G' = I_{\text{out}}(1 - S)$$
  $$B' = I_{\text{out}}\left(1 + \frac{S \cos(H_3)}{\cos(\frac{\pi}{3} - H_3) + \epsilon}\right)$$
  $$R' = 3 I_{\text{out}} - (G' + B')$$

Nilai akhir dipotong (*clipped*) ke rentang $[0, 1]$ dan dikonversi kembali ke citra PNG 8-bit.

---

## 3. Formulasi Matematis 9 Metrik Evaluasi (`metrics.py`)

### A. Metrik Full-Reference (Membandingkan Citra Hasil $Y$ dengan Referensi $X$)

1. **MSE (*Mean Squared Error*)** — *lebih kecil lebih baik* (skala $0\text{–}255$):
   $$\text{MSE} = \frac{1}{3 H_{\text{img}} W} \sum_{c \in \{R,G,B\}} \sum_{y=1}^{H_{\text{img}}} \sum_{x=1}^{W} \left(255 X(x, y, c) - 255 Y(x, y, c)\right)^2$$

2. **PSNR (*Peak Signal-to-Noise Ratio*)** — *lebih besar lebih baik* (satuan $\text{dB}$):
   $$\text{PSNR} = 10 \log_{10}\left(\frac{255^2}{\text{MSE}}\right)$$

3. **SSIM (*Structural Similarity Index*, Wang et al., 2004)** — *mendekati $1$ lebih baik*:
   Dihitung pada kanal luminansi BT.601 ($L = 0.299R + 0.587G + 0.114B$) skala $0\text{–}255$ menggunakan jendela Gaussian $11 \times 11$ ($\sigma = 1.5$):
   $$\text{SSIM}(x, y) = \frac{(2\mu_x \mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
   dengan $C_1 = (0.01 \times 255)^2$ dan $C_2 = (0.03 \times 255)^2$.

4. **PCQI (*Patch-based Contrast Quality Index*, Wang et al., 2015)** — *lebih besar lebih baik*:
   $$\text{PCQI}(x, y) = q_c(x, y) \cdot q_s(x, y) \cdot q_i(x, y)$$
   dengan komponen perubahan kontras $q_c$, kemiripan struktur $q_s$, dan distorsi intensitas rata-rata $q_i$ ($C = 3.0$, $L = 256.0$):
   $$q_c = \frac{4}{\pi} \arctan\left(\frac{\sigma_{xy} + C}{\sigma_x^2 + C}\right), \quad q_s = \frac{\sigma_{xy} + C}{\sigma_x \sigma_y + C}, \quad q_i = \exp\left(-\frac{|\mu_x - \mu_y|}{L}\right)$$

---

### B. Metrik No-Reference (Menilai Kualitas Citra Hasil Enhancement Secara Mandiri)

5. **UIQM (*Underwater Image Quality Measure*, Panetta et al., 2016)** — *lebih besar lebih baik*:
   $$\text{UIQM} = c_1 \cdot \text{UICM} + c_2 \cdot \text{UISM} + c_3 \cdot \text{UIConM}$$
   dengan bobot $c_1 = 0.0282$, $c_2 = 0.2953$, dan $c_3 = 3.5753$:
   - **UICM** (*Colorfulness*): dihitung dari komponen oponen warna $RG = R - G$ dan $YB = \frac{R+G}{2} - B$ menggunakan *alpha-trimmed mean* ($\alpha = 0.1$).
   - **UISM** (*Sharpness*): rata-rata terbobot ($0.299R + 0.587G + 0.114B$) dari ukuran EME (*Enhancement Measure Estimation*) pada peta tepi Sobel tiap kanal.
   - **UIConM** (*Contrast*): ukuran kontras Michelson logaritmik pada blok non-overlap $8 \times 8$.

6. **UCIQE (*Underwater Color Image Quality Evaluation*, Yang & Sowmya, 2015)** — *lebih besar lebih baik*:
   Dihitung pada ruang warna CIELab ($D65$):
   $$\text{UCIQE} = c_1 \cdot \sigma_c + c_2 \cdot \text{con}_l + c_3 \cdot \mu_s$$
   dengan $c_1 = 0.4680$, $c_2 = 0.2745$, $c_3 = 0.2576$, di mana $\sigma_c$ adalah standar deviasi kroma ($C_{ab} = \sqrt{a^2 + b^2}/100$), $\text{con}_l$ adalah selisih rata-rata $1\%$ piksel luminansi tertinggi dan terendah, serta $\mu_s$ adalah rata-rata saturasi ($C_{ab}/L$).

7. **AG (*Average Gradient*, Xue et al., 2024 Eq. 36)** — *lebih besar berarti tepi/detail lebih tajam*:
   $$\text{AG} = \frac{1}{(H_{\text{img}}-1)(W-1)} \sum_{y=1}^{H_{\text{img}}-1} \sum_{x=1}^{W-1} \sqrt{\frac{\left(g(x,y) - g(x, y+1)\right)^2 + \left(g(x,y) - g(x+1, y)\right)^2}{2}}$$
   di mana $g(x, y) \in [0, 1]$ adalah citra grayscale luminansi.

8. **IE (*Image Entropy*)** — *lebih besar berarti kekayaan informasi intensitas lebih tinggi* (maksimum $8$ bit):
   $$\text{IE} = -\sum_{k=0}^{255} p(k) \log_2 p(k)$$
   dengan $p(k)$ adalah probabilitas kemunculan intensitas pada bin ke-$k$.

9. **NIQE (*Natural Image Quality Evaluator*, Mittal et al., 2013)** — *lebih kecil lebih baik*:
   Menghitung jarak Mahalanobis yang dimodifikasi antara distribusi statistik koefisien *Mean Subtracted Contrast Normalized* (MSCN) dua skala citra terhadap model statistik citra alami (*pristine*):
   $$\hat{I}(x, y) = \frac{Y_{601}(x, y) - \mu(x, y)}{\sigma(x, y) + 1}$$
   $$\text{NIQE} = \sqrt{(\boldsymbol{\mu}_p - \boldsymbol{\mu}_d)^T \left(\frac{\boldsymbol{\Sigma}_p + \boldsymbol{\Sigma}_d}{2}\right)^{-1} (\boldsymbol{\mu}_p - \boldsymbol{\mu}_d)}$$
   dengan $(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ berasal dari parameter model *pristine* (`niqe_params.npz`) dan $(\boldsymbol{\mu}_d, \boldsymbol{\Sigma}_d)$ dari estimasi *Asymmetric Generalized Gaussian Distribution* (AGGD) pada citra hasil enhancement.