# Label degradasi UIEB (raw-890)

Dibuat oleh `python src/labeling/run_labeling.py`.

| File | Isi |
|---|---|
| `labels.csv` | 890 citra: 5 fitur, rata-rata kanal, `cluster`, `dist_to_centroid`, `manual_label` (kosong, untuk koreksi manual) |
| `centroids.csv` | centroid akhir (ruang persentil) + median fitur asli per cluster |
| `verification/<kelas>.jpg` | semua anggota cluster, diurutkan dari yang paling dekat ke centroid |

## Fitur

Semua citra di-resize (sisi terpanjang 512 px), nilai piksel dinormalisasi ke [0,1].

| Fitur | Rumus | Sumber |
|---|---|---|
| `ratio_rg` | μR / μG | atenuasi merah, kompensasi Ancuti di Wong et al. 2019 (IEICE E102-A) Eq. 1 |
| `ratio_rb` | μR / μB | idem |
| `brightness` | mean intensitas (luminance) | Xue et al. 2024 (Vis. Comput.) Eq. 10 |
| `contrast` | std intensitas | Xue et al. 2024 Eq. 11 |
| `avg_gradient` | AG | Xue et al. 2024 Eq. 36 |

## Clustering

K-Means dengan centroid awal dari definisi kelas (lihat `src/labeling/cluster.py`).
Sebelum clustering, vektor fitur diolah dulu:

1. **Log-rasio.** Atenuasi di air bersifat eksponensial (Beer-Lambert), jadi log(R/G) sebanding dengan selisih koefisien atenuasi.
2. **Rotasi pasangan rasio.** log(R/G) dan log(R/B) berkorelasi 0,96, sehingga pada data mentah keduanya hanya mengukur "seberapa hilang merahnya". Pasangan ini diubah menjadi `red_loss` dan `hue = log(G/B)` (positif = hijau, negatif = biru). Tanpa rotasi ini, K-Means tidak bisa membedakan green cast dari blue cast.
3. **Peringkat persentil** per sumbu, agar tahan outlier dan skalanya setara.

**K = 6, bukan 5.** Sekitar 20% citra UIEB degradasinya ringan. Dengan K = 5, kelompok ini menarik centroid green cast sampai cluster itu berubah menjadi "citra paling bersih". Karena itu ditambahkan cluster `mild` yang tidak dipakai sebagai kelas degradasi.

| Cluster | n | median R/G | median R/B | brightness | contrast | AG |
|---|---|---|---|---|---|---|
| green_cast | 98 | 0.251 | 0.320 | 0.385 | 0.110 | 0.017 |
| blue_cast | 178 | 0.458 | 0.365 | 0.379 | 0.169 | 0.028 |
| low_illumination | 91 | 0.619 | 0.734 | 0.360 | 0.163 | 0.025 |
| hazy_low_contrast | 195 | 0.797 | 0.846 | 0.517 | 0.103 | 0.014 |
| mixed | 146 | 0.140 | 0.105 | 0.363 | 0.102 | 0.011 |
| mild | 182 | 0.796 | 0.825 | 0.483 | 0.180 | 0.036 |

## Verifikasi manual

Dari tiap cluster diambil 40 sampel acak (seed 42), lalu tiap citra dinilai secara visual apakah sesuai definisi kelasnya.

| Cluster | Sesuai | Catatan |
|---|---|---|
| green_cast | ~35/40 | hijau/toska; yang meleset berwarna cukup natural atau kebiruan |
| blue_cast | ~37/40 | yang meleset cenderung toska |
| low_illumination | ~17/40 | **lemah**; banyak citra berwarna natural dengan kecerahan sedang |
| hazy_low_contrast | ~33/40 | pudar/berkabut, termasuk air keruh kekuningan |
| mixed | ~37/40 | cast biru/toska ekstrem disertai kontras rendah |
| mild | ~34/40 | relatif bersih |

Kelas low illumination lemah karena keterbatasan data, bukan karena salah implementasi. UIEB hanya punya sekitar 45 citra dengan brightness < 0,25, dan sebagian besar juga ber-cast biru, sehingga sesuai definisi mereka masuk `mixed` (24 dari 45). Citra gelap tanpa cast kuat jumlahnya sedikit, sehingga centroid low_illumination bergeser ke area "redup sedang". Sebelum dipakai di eksperimen, kelas ini perlu dikoreksi lewat kolom `manual_label`.
