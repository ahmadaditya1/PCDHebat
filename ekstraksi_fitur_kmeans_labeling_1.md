# Ekstraksi Fitur, K-Means, dan Labeling Dataset (Tahap 1)

## Tugas

1. Ekstraksi 5 fitur per citra: rasio atenuasi R-G, rasio atenuasi R-B, rata-rata kecerahan global, kontras global (std intensitas), dan ketajaman tekstur (average gradient).
2. Fitur disusun menjadi vektor, lalu di-cluster dengan K-Means yang centroidnya mewakili green cast, blue cast, low illuminance, hazy/low contrast, dan mixed.
3. Hasil cluster diverifikasi dengan melihat citra secara manual.
4. Hasil disimpan ke folder labeling dataset.

## 1. Pengecekan data dan referensi

- **Dataset:** UIEB, terdiri dari `Dataset/raw-890` (890 citra degradasi) dan `Dataset/reference-890` (890 citra referensi). Yang diberi label adalah citra raw.
- **Jumlah citra yang dipakai:** semua 890, karena ekstraksi fiturnya ringan (sekitar 1–2 menit).
- **Paper referensi:** teksnya diekstrak dengan `pdftotext`, lalu dicari rumus yang relevan.

| Fitur | Rumus | Sumber |
|---|---|---|
| Rasio atenuasi R-G | μR / μG | Diturunkan dari kompensasi kanal Ancuti yang bergantung pada (Ḡ − R̄); Wong et al. 2019, IEICE E102-A, Eq. 1 |
| Rasio atenuasi R-B | μR / μB | Sama seperti di atas, memakai (Ḡ − B̄) |
| Rata-rata kecerahan | mean intensitas (luminance 0.299R + 0.587G + 0.114B) | Xue et al. 2024, Vis. Comput. 40, Eq. 10 |
| Kontras global | std intensitas | Xue et al. 2024, Eq. 11 |
| Average gradient | AG = 1/((X−1)(Y−1)) Σ √(((f(a,b)−f(a+1,b))² + (f(a,b)−f(a,b+1))²)/2) | Xue et al. 2024, Eq. 36 |

Catatan: rumus rasio R/G dan R/B tidak tertulis langsung di paper. Rumus ini diturunkan dari suku kompensasi Ancuti, jadi di paper sebaiknya ditulis sebagai turunan.

Pra-proses: setiap citra di-resize sehingga sisi terpanjangnya 512 px. Tujuannya agar average gradient bisa dibandingkan antar-citra, karena resolusi asli UIEB beragam. Nilai piksel dinormalisasi ke [0,1].

## 2. Distribusi fitur (890 citra)

| Fitur | p5 | p25 | p50 | p75 | p95 |
|---|---|---|---|---|---|
| ratio_rg | 0.045 | 0.299 | 0.574 | 0.798 | 0.972 |
| ratio_rb | 0.033 | 0.288 | 0.579 | 0.830 | 1.139 |
| brightness | 0.254 | 0.361 | 0.429 | 0.498 | 0.567 |
| contrast | 0.065 | 0.104 | 0.136 | 0.173 | 0.232 |
| avg_gradient | 0.006 | 0.013 | 0.020 | 0.031 | 0.048 |

Temuan penting: korelasi ratio_rg dan ratio_rb adalah 0.68, dan setelah diubah ke skala log naik menjadi 0.96. Artinya kedua rasio hampir hanya mengukur satu hal, yaitu seberapa hilang kanal merah.

## 3. Percobaan clustering

Setiap varian dinilai dari median fitur anggota tiap cluster, terutama nilai G/B (>1 berarti hijau, <1 berarti biru).

| # | Varian | Hasil |
|---|---|---|
| 1 | K-Means K=5, fitur distandarisasi, centroid awal dari prototipe kelas | Gagal. Cluster "green" punya G/B 0.93, sedangkan cluster "blue" berisi citra yang relatif normal. |
| 2 | Sama dengan #1, ditambah PCA whitening untuk 5 fitur | Gagal. Cluster "blue" punya G/B 1.04. |
| 3 | Rasio diubah ke log, distandarisasi atau di-whitening | Gagal. Tidak ada cluster yang memisahkan hijau dari biru. |
| 4 | Seeded K-Means (Basu et al. 2002), seed dipilih dari citra yang paling sesuai definisi tiap kelas | Gagal. Centroid tetap bergeser keluar dari maknanya. |
| 5 | Whitening khusus pasangan rasio + seeded K-Means | Gagal. Sumbu hijau-biru jadi didominasi outlier, sehingga cluster green hanya berisi sekitar 20–40 citra hijau ekstrem. |
| 6 | Log-rasio dirotasi menjadi (red_loss, hue) + peringkat persentil, K=5 | Hampir berhasil. Blue, hazy, dan mixed sesuai, tetapi cluster "green" berubah menjadi kumpulan citra paling bersih. |
| 7 | Sama dengan #6, tetapi K=6 (ditambah cluster "mild") | **Dipilih.** Kelima kelas sesuai definisi, kecuali low illumination yang masih lemah. |
| 8 | Sama dengan #7, dengan bobot sumbu brightness 1.5–2× | Tidak membantu low illumination dan malah merusak cluster green. Tidak dipakai. |

Pengecekan visual sebelum memutuskan:
- **Sweep G/B:** 40 citra diurutkan menurut log(G/B). Hasilnya konsisten: nilai negatif tampak biru, positif tampak hijau/toska. Jadi fiturnya bekerja dengan baik; yang bermasalah adalah geometri ruang fitur untuk K-Means.
- **32 citra tergelap:** citra yang benar-benar gelap (brightness < ~0.25, sekitar 45 citra) kontrasnya sedang, bukan rendah, dan sebagian besar juga ber-cast biru.

## 4. Metode final

Ruang fitur untuk K-Means (lihat `src/labeling/cluster.py`):

1. **Skala log.** l_rg = log(R/G + 0.02) dan l_rb = log(R/B + 0.02). Dasarnya, atenuasi di air bersifat eksponensial (Beer-Lambert), sehingga log-rasio sebanding dengan selisih koefisien atenuasi.
2. **Rotasi.** Pasangan log-rasio diubah menjadi dua sumbu:
   - `red_loss = −(l_rg + l_rb)/2`, yaitu seberapa kuat merah teratenuasi.
   - `hue = l_rb − l_rg = log(G/B)`, positif berarti hijau dan negatif berarti biru.
3. **Peringkat persentil.** Kelima sumbu (red_loss, hue, brightness, contrast, avg_gradient) diubah ke peringkat persentil [0,1].
4. **K-Means K=6.** Centroid awal diambil dari prototipe berikut, dalam satuan persentil:

| Kelas | red_loss | hue | brightness | contrast | AG |
|---|---|---|---|---|---|
| green_cast | 0.80 | 0.85 | 0.50 | 0.50 | 0.50 |
| blue_cast | 0.80 | 0.15 | 0.50 | 0.50 | 0.50 |
| low_illumination | 0.40 | 0.50 | 0.05 | 0.25 | 0.40 |
| hazy_low_contrast | 0.40 | 0.50 | 0.55 | 0.05 | 0.10 |
| mixed | 0.95 | 0.50 | 0.25 | 0.15 | 0.20 |
| mild | 0.20 | 0.50 | 0.60 | 0.75 | 0.75 |

Alasan memakai K=6: sekitar 20% citra UIEB hanya terdegradasi ringan. Dengan K=5, citra-citra ini menarik salah satu centroid keluar dari maknanya. Cluster `mild` menampung mereka dan tidak dipakai sebagai kelas degradasi.

## 5. Hasil clustering

| Cluster | n | median R/G | median R/B | brightness | contrast | AG |
|---|---|---|---|---|---|---|
| green_cast | 98 | 0.251 | 0.320 | 0.385 | 0.110 | 0.017 |
| blue_cast | 178 | 0.458 | 0.365 | 0.379 | 0.169 | 0.028 |
| low_illumination | 91 | 0.619 | 0.734 | 0.360 | 0.163 | 0.025 |
| hazy_low_contrast | 195 | 0.797 | 0.846 | 0.517 | 0.103 | 0.014 |
| mixed | 146 | 0.140 | 0.105 | 0.363 | 0.102 | 0.011 |
| mild | 182 | 0.796 | 0.825 | 0.483 | 0.180 | 0.036 |

## 6. Verifikasi manual

Dari setiap cluster diambil 40 sampel acak (seed 42). Setiap citra dinilai secara visual apakah sesuai dengan definisi kelasnya.

| Cluster | Sesuai | Catatan |
|---|---|---|
| green_cast | ~35/40 | Hijau/toska. Yang meleset berwarna cukup natural atau kebiruan. |
| blue_cast | ~37/40 | Yang meleset cenderung toska. |
| low_illumination | **~17/40** | Lemah. Banyak citra berwarna natural dengan kecerahan sedang. |
| hazy_low_contrast | ~33/40 | Pudar/berkabut, termasuk air keruh kekuningan. |
| mixed | ~37/40 | Cast biru/toska ekstrem disertai kontras rendah. |
| mild | ~34/40 | Relatif bersih. |

Penjelasan untuk low illumination: UIEB hanya punya sekitar 45 citra yang benar-benar gelap. Sebagian besar juga ber-cast biru, sehingga sesuai definisi mereka masuk ke `mixed` (24 dari 45). Akibatnya centroid low_illumination bergeser ke area "redup sedang". Mengurutkan anggota berdasarkan jarak ke centroid juga tidak membantu, karena citra yang paling gelap justru paling jauh dari centroid.

## 7. File yang dibuat

| Path | Isi |
|---|---|
| `src/labeling/features.py` | Ekstraksi 5 fitur |
| `src/labeling/cluster.py` | Transformasi ruang fitur dan K-Means |
| `src/labeling/run_labeling.py` | Pipeline lengkap: fitur → cluster → CSV → lembar verifikasi |
| `Dataset/labeling/labels.csv` | Data 890 citra: 5 fitur, mean R/G/B, `cluster`, `dist_to_centroid`, `manual_label` (kosong) |
| `Dataset/labeling/centroids.csv` | Centroid akhir dan median fitur per cluster |
| `Dataset/labeling/verification/<kelas>.jpg` | Semua anggota cluster beserta nama file, diurutkan dari yang terdekat ke centroid |
| `Dataset/labeling/README.md` | Ringkasan metode dan hasil verifikasi |

Untuk menjalankan ulang dari root repo:

```
python src/labeling/run_labeling.py
```

Kebutuhan: opencv-python, numpy, scikit-learn, scipy. pandas tidak diperlukan.

Hal yang sengaja tidak dilakukan:
- Citra tidak disalin ke folder per kelas, karena akan menggandakan sekitar 636 MB di git. Label cukup dibaca dari `labels.csv`.
- Belum ada perubahan yang di-commit.

## 8. Keputusan yang perlu diambil tim

1. Tetap memakai K=6 dengan cluster `mild`, atau memaksa K=5.
2. Kelas low_illumination dikoreksi manual lewat kolom `manual_label`, atau digabung dengan `mixed`.
3. Menentukan apakah cluster `mild` ikut dipakai di eksperimen enhancement, misalnya sebagai kontrol.
