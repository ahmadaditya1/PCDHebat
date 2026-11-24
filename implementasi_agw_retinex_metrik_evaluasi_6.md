# Implementasi Hibrida AGW-Retinex + Evaluasi 9 Metrik (Tahap 6)

Dokumen ini meneruskan tahap labeling (`_1`), SGW (`_2`), CLAHE-HSI (`_3`), MSRCR (`_4`),
DWT-Haar (`_5`), AGW murni (`implementasi_agw_1.md`), dan hibrida ARW-UIE
(`dokumentasi_teknis_matematis_arw_uie.md`). Pengerjaan: 24 November 2026, mengikuti
`plan_agw_retinex.md`.

Ruang lingkup: implementasi kaskade **AGW (warna) → Multi-Scale Retinex pada intensitas
(iluminasi) → rekonstruksi rasio warna**, lalu evaluasi 9 metrik pada seluruh 886 citra
dataset UIEB yang sudah dilabeli.

## Hasil

- Modul algoritma `src/Metode/AGW_Retinex.py` (NumPy murni) dan runner
  `src/Metode/agw_retinex_eval.py` tersedia; tahap AGW-nya **identik bit-per-bit** dengan
  `AGW.enhance` milik repo (selisih maks **0,0**).
- Uji mandiri: konvolusi FFT vs langsung galat **1,22e-15**, pelestarian rasio warna
  **4,44e-16**, output selalu [0,1] tanpa NaN.
- Runner mengevaluasi **886/886** pasangan UIEB; pairing **886 md5, 0 fallback**; tidak ada
  sel kosong/NaN/inf pada 19 kolom.
- Agregat `SEMUA`: PSNR **14,18517 dB**, SSIM **0,79629**, PCQI **0,91694**,
  UIQM **2,98202**, UCIQE **0,36299**, AG **0,04630**, IE **7,30534**, NIQE **4,35255**.
- AG tertinggi (**0,04630**) dan PCQI kedua tertinggi (**0,91694**) di antara tujuh metode
  yang sudah dievaluasi; NIQE 4,35255 hanya kalah tipis dari CLAHE (4,29165).
- Waktu algoritma **0,22–1,01 s/citra** (kriteria plan ≤1,5 s terpenuhi).

| Artefak | Hasil |
|---|---|
| `Dataset/hasil/agw_retinex/` | 886 PNG enhancement |
| `Dataset/hasil/metrik_agw_retinex.csv` | 886 baris, 19 kolom metrik per citra |
| `Dataset/hasil/ringkasan_metrik_agw_retinex.csv` | mean, median, std per kelas/total |
| `Dataset/hasil/grafik_metrik_agw_retinex.png` | grid 3×3 metrik |
| `Dataset/hasil/contoh_hasil_agw_retinex.png` | input–AGW-Retinex–reference per kelas |
| `Dataset/hasil/komparasi_metode.csv` | agregat 7 metode (`--compare`) |
| `Dataset/hasil/komparasi_menang_per_citra.csv` | hitungan menang per citra (`--compare`) |

## Metode

**Tahap 1 — AGW (domain warna).** Kompensasi kanal R/B berbasis kanal G
(`R_c = R + γ(Ḡ−R̄)(1−R)G`, idem untuk B, `γ = 1`), lalu penyeimbangan adaptif dengan
gabungan rata-rata global dan rata-rata lokal 21×21 (`L = 10`, `λ = 0,75`):
`X̄' = λX̄_glob + (1−λ)X̄_loc`, `m = mean((R̄'+Ḡ'+B̄')/3)`, `X̂ = clip(X · m / X̄')`.
Rata-rata lokal dihitung dengan cumulative sum separable (O(HW)).

**Tahap 2 — MSR pada intensitas.** `V = mean(Î_AGW)`,
`MSR = Σ w_k [ln(V+ε) − ln(G_{σ_k}*V + ε)]`, `σ ∈ {15, 80, 250}`, `w_k = 1/3`.
Konvolusi Gaussian dikerjakan di domain frekuensi (FFT 1D separable, border `reflect`,
kernel dipotong 3σ). Lalu regangan persentil 1%–99% ke [0,1].

**Tahap 3 — rekonstruksi rasio.** `I_out,c = clip(Î_AGW,c · V_enh / (V+ε), 0, 1)`.
Karena seluruh kanal dikalikan peta rasio yang sama, `R/G` dan `B/G` hasil AGW terjaga
mutlak — inilah alasan tahap kontras tidak menimbulkan distorsi warna baru.

Dimensi, rentang, dan jumlah kanal dipertahankan; citra dengan rentang persentil menyusut
(di bawah `ε`) dibiarkan apa adanya, bukan dipaksa ke 0,5.

## Validasi pelaksanaan

| Langkah | Hasil |
|---|---|
| Self-test modul | lolos; AGW identik `AGW.enhance` (galat 0,0), rasio warna terjaga (4,44e-16) |
| Enam sampel (1/kelas) | 100 bluecast, 539 greencast, 101 hazy, 755 lowlight, 10139 mixed, 116 mild berhasil |
| Smoke test | 25 citra, 19 kolom terisi, 0 kosong/NaN, 2,70 s/citra |
| Run penuh | 886 citra, 886 PNG, 886 baris; 8 shard paralel, 27,3 menit |
| Validasi nilai | 0 NaN/inf; PSNR 5,29–23,66 dB, SSIM 0,353–0,959 |

Waktu algoritma pada enam sampel: 0,22–1,01 s (800×450: 0,51 s; 1280×720: 1,01 s).
Perubahan statistik intensitas tahap Retinex pada sampel yang sama:

| File | Ukuran | Waktu | v_mean | v_std | clip | ratio_max |
|---|---|---:|---:|---:|---:|---:|
| `100_img_bluecast.png` | 800×450 | 0,51 s | 0,489 → 0,553 | 0,130 → 0,199 | 2,6% | 1,93 |
| `539_img_greencast.png` | 500×333 | 0,22 s | 0,347 → 0,547 | 0,138 → 0,213 | 8,6% | 2,16 |
| `101_img_hazy.png` | 550×363 | 0,27 s | 0,515 → 0,674 | 0,139 → 0,200 | 1,5% | 2,24 |
| `755_img_lowlight.png` | 1280×720 | 1,01 s | 0,303 → 0,606 | 0,182 → 0,209 | 7,5% | 5,42 |
| `10139_img_mixed.png` | 640×360 | 0,28 s | 0,526 → 0,725 | 0,094 → 0,166 | 12,4% | 1,86 |
| `116_img_mild.png` | 1024×709 | 0,79 s | 0,493 → 0,593 | 0,137 → 0,198 | 4,1% | 2,66 |

Kontras intensitas naik di keenam sampel, tetapi `v_mean` juga naik 6–30 poin persen dan
1,5–12,4% piksel terkena clip. Angka ini yang nanti menjelaskan penalti metrik
full-reference (lihat "Temuan utama" butir 2).

## Hasil evaluasi penuh (886 citra)

### Rata-rata metrik per kelas

| Kelas | n | MSE | PSNR (dB) | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greencast | 130 | 2266,58 | 15,3848 | 0,8204 | 0,7830 | **1,0067** | 2,9354 | 0,3343 | **0,0499** | **7,4517** | 4,1273 |
| bluecast | 175 | 4404,01 | 12,3581 | 0,7736 | 0,7178 | 0,8148 | **3,0170** | 0,4103 | 0,0465 | 7,1721 | 4,7270 |
| hazy | 164 | **1916,07** | **16,4458** | **0,8428** | **0,8041** | 0,9982 | 3,0349 | 0,3273 | 0,0475 | 7,3724 | **4,0182** |
| lowlight | 51 | 5102,74 | 11,9681 | 0,7304 | 0,6932 | 0,8092 | 2,9708 | **0,4169** | 0,0404 | 7,3219 | 5,0510 |
| mixed | 196 | 3177,19 | 14,0694 | 0,7724 | 0,7294 | 0,9821 | 2,9216 | 0,3440 | 0,0387 | 7,2805 | 4,5475 |
| mild | 170 | 3527,14 | 13,7664 | 0,8038 | 0,7723 | 0,8323 | 3,0037 | 0,3763 | 0,0527 | 7,2896 | 4,0276 |
| **SEMUA** | **886** | **3230,45** | **14,1852** | **0,7963** | **0,7550** | **0,9169** | **2,9820** | **0,3630** | **0,0463** | **7,3053** | **4,3526** |

Median dan std tersedia di `ringkasan_metrik_agw_retinex.csv`. Arah metrik: MSE dan NIQE
lebih kecil lebih baik, sisanya lebih besar lebih baik.

Statistik bantu dari kolom info: intensitas rata-rata **0,419 → 0,570**, std keluaran
**0,099–0,319** (rata-rata 0,206), dan **115 citra** berakhir dengan `i_mean_after > 0,7`.

Sebaran per citra: PSNR kuartil 25/50/75 = **11,82 / 14,18 / 16,52 dB** (236 citra < 12 dB,
32 citra > 20 dB), SSIM < 0,5 pada 9 citra, NIQE > 8 pada 32 citra (maksimum 16,22).

### Temuan utama

1. **Tahap Retinex melakukan tugasnya pada kontras.** Dibanding tahap AGW-nya sendiri,
   PCQI naik **0,651 → 0,917 (+40,8%)**, AG **0,02196 → 0,04630 (+110,8%)**, IE
   **6,671 → 7,305 (+9,5%)**, dan UCIQE **0,251 → 0,363 (+44,4%)**. AG 0,04630 adalah nilai
   tertinggi dari seluruh tujuh metode; PCQI hanya di bawah CLAHE-HSI (0,97603).
2. **Metrik full-reference membayar ongkos tersebut.** PSNR turun dari 16,37 (AGW) ke 14,19
   dB dan SSIM dari 0,839 ke 0,796; AGW menang PSNR pada **610/886** citra. Sebabnya
   terukur, bukan dugaan: keluaran rata-rata **0,572** sementara reference **0,439**
   (1,30× lebih terang), dan korelasi `PSNR` terhadap `mean_after` = **−0,72**. Semakin
   terang hasilnya, semakin jauh dari reference UIEB yang tonalnya relatif datar.
3. **Citra yang paling terangkat paling terpukul.** Kuintil `mean_before` terendah
   (rata-rata 0,286) mendapat PSNR 12,91 dB, kuintil tertinggi (0,544) 14,94 dB; selisih
   terhadap AGW justru terbesar di tengah distribusi (3,08–3,15 dB).
4. **Kelas `hazy` tetap kasus terbaik** (PSNR 16,45 dB, SSIM 0,843, NIQE 4,02) dan
   **`lowlight`/`bluecast` terburuk** (11,97/12,36 dB). Polanya identik dengan MSRCR:
   reference UIEB untuk dua kelas itu masih mempertahankan cast atmosfer, sehingga hasil
   yang lebih "bersih" justru dihukum MSE/PSNR.
5. **Naturalness membaik dibanding AGW.** NIQE 4,97 → 4,35, menang pada **714/886** citra.
   Ini kebalikan dari PSNR: normalisasi iluminasi membuat tekstur lebih mirip statistik
   citra alami, sekaligus menjauh dari reference ber-cast.
6. **UIQM justru turun** (AGW 3,26 → 2,98) karena UIQM menghargai *colorfulness*, sedangkan
   rantai AGW + rasio warna menghasilkan warna lebih netral. UCIQE 0,363 masih di bawah
   MSRCR (0,419) dan CLAHE (0,431) karena saturasi ikut turun saat intensitas dinaikkan.
7. **Kelas `mild` anomali kecil**: PSNR 13,77 dB, padahal secara visual kelas ini paling
   mudah. Citra `mild` umumnya sudah cukup terang, sehingga regangan persentil mendorongnya
   makin jauh dari reference (AGW saja 18,62 dB).

## Komparasi agregat (SEMUA, n=886)

| Metode | MSE | PSNR ↑ | SSIM ↑ | PCQI ↑ | UIQM ↑ | UCIQE ↑ | AG ↑ | IE ↑ | NIQE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGW | **1768,32** | 16,97294 | 0,82669 | 0,67214 | **5,50504** | 0,34064 | 0,02544 | 6,91250 | 5,11801 |
| CLAHE-HSI | 1814,54 | 16,68411 | **0,88025** | **0,97603** | 3,75424 | 0,43081 | 0,04418 | 7,41105 | **4,29165** |
| MSRCR | 2700,42 | 15,02695 | 0,79602 | 0,84067 | 2,98969 | 0,41932 | 0,04239 | 7,33183 | 4,54375 |
| DWT-Haar | 832,73 | **21,06286** | 0,87468 | 0,73535 | 4,14042 | **0,51136** | 0,02691 | **7,53994** | 5,70307 |
| AGW (λ=0,75) | 1811,20 | 16,37081 | 0,83863 | 0,65113 | 3,25883 | 0,25140 | 0,02196 | 6,67141 | 4,97026 |
| ARW-UIE | 3191,23 | 14,17118 | 0,72747 | 0,55585 | 3,31992 | 0,25648 | 0,02831 | 6,69318 | 5,16792 |
| **AGW-Retinex** | 3230,45 | 14,18517 | 0,79629 | 0,91694 | 2,98202 | 0,36299 | **0,04630** | 7,30534 | 4,35255 |

Kemenangan per citra AGW-Retinex (886 pasangan yang sama, dari
`komparasi_menang_per_citra.csv`):

| vs | PSNR | SSIM | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGW | 263 | 330 | **707** | 20 | 513 | **813** | 651 | 698 |
| CLAHE-HSI | 292 | 173 | 391 | 197 | 109 | 550 | 386 | 400 |
| MSRCR | 177 | 246 | **730** | 474 | 210 | **732** | 312 | 412 |
| DWT-Haar | 97 | 240 | **697** | 73 | 0 | **854** | 242 | **813** |
| AGW | 276 | 303 | **724** | 77 | **881** | **856** | 721 | 714 |
| ARW-UIE | **430** | **646** | **883** | 24 | **885** | **843** | **831** | **741** |

Per kelas (PSNR / SSIM / NIQE; `AGWR` = metode ini):

| Kelas | PSNR AGWR | SGW | CLAHE | MSRCR | DWT | AGW | ARW | SSIM AGWR | SSIM CLAHE | SSIM AGW | NIQE AGWR | NIQE CLAHE | NIQE MSRCR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greencast | 15,38 | 16,01 | 14,66 | 15,89 | **20,05** | 16,12 | 15,66 | 0,820 | **0,874** | 0,811 | 4,13 | **4,11** | 4,53 |
| bluecast | 12,36 | 17,06 | 17,20 | 12,90 | **21,68** | 16,69 | 12,50 | 0,774 | 0,886 | **0,912** | 4,73 | **4,52** | 4,89 |
| hazy | 16,45 | 16,47 | 17,50 | **17,88** | **21,43** | 15,45 | 15,57 | 0,843 | **0,885** | 0,748 | **4,02** | 4,10 | 4,08 |
| lowlight | 11,97 | 16,13 | **18,03** | 13,01 | **20,44** | 14,79 | 11,34 | 0,730 | **0,877** | 0,773 | 5,05 | **4,96** | 4,93 |
| mixed | 14,07 | 15,27 | 15,14 | 15,13 | **19,55** | 15,49 | 14,64 | 0,772 | **0,891** | 0,848 | 4,55 | **4,51** | 5,00 |
| mild | 13,77 | **20,32** | 18,29 | 14,29 | **22,78** | 18,62 | 13,71 | 0,804 | **0,864** | 0,881 | 4,03 | **3,93** | 4,00 |
| **SEMUA** | 14,19 | 16,97 | 16,68 | 15,03 | **21,06** | 16,37 | 14,17 | 0,796 | **0,880** | 0,839 | 4,35 | **4,29** | 4,54 |

### Cara membaca hasil ini

- **AGW-Retinex adalah metode dengan kontras terbaik kedua dan naturalness terbaik kedua**,
  tetapi **bukan** metode dengan kemiripan full-reference terbaik. Posisinya jelas berbeda
  dari DWT (menang PSNR/UCIQE/IE, lemah di kontras lokal & NIQE) dan CLAHE (menang
  struktur/kontras lokal, lemah di PSNR).
- Dibanding **ARW-UIE** — hibrida 3-domain dari repo ini — AGW-Retinex menang di 7 dari 9
  metrik (semua kecuali MSE dan UIQM; PSNR 14,185 vs 14,171 dB) dan pada mayoritas citra
  (PSNR 430/886, SSIM 646/886, PCQI 883/886). Artinya DWT + pyramidal fusion ARW-UIE
  **tidak** memberi nilai tambah pada dataset ini; biaya kompleksitasnya tidak terbayar.
  Ini temuan yang layak dilaporkan apa adanya.
- Klaim yang tidak didukung data: "AGW-Retinex mengungguli MSRCR pada PSNR". Yang benar:
  SSIM praktis sama (0,79629 vs 0,79602), PSNR **lebih rendah** 0,84 dB, sementara kontras
  (PCQI +9,1%, AG +9,2%), kestabilan warna (UCIQE per kelas 0,327–0,417 vs MSRCR
  0,385–0,445) dan NIQE (4,35 vs 4,54) lebih baik.

## Kriteria keberhasilan plan

| # | Kriteria | Target | Hasil | Status |
|---|---|---|---|---|
| 1 | NumPy murni, tanpa OpenCV/skimage/scipy | wajib | hanya NumPy + PIL (I/O) | terpenuhi |
| 2 | Waktu algoritma ≤ 1,5 s/citra HD | ≤1,5 s | 0,51 s (800×450), 1,01 s (1280×720) | terpenuhi |
| 3 | 886 pasangan via md5, tanpa fallback | 886 | 886 md5 (0 nama/override) | terpenuhi |
| 4 | PSNR > MSRCR | >15,03 | 14,19 | **tidak terpenuhi** |
| 5 | SSIM > MSRCR | >0,79602 | 0,79629 | terpenuhi (margin 0,0003 — praktis seri) |
| 6 | PCQI/AG/IE meningkat signifikan vs AGW | naik | +40,8% / +110,8% / +9,5% | terpenuhi |
| 7 | CSV 886 baris tanpa sel kosong/NaN/inf | 886 | 886 baris, 19 kolom, 0 sel invalid | terpenuhi |
| 8 | 886 PNG + ringkasan + grafik + montase | lengkap | lengkap (+2 CSV komparasi) | terpenuhi |

Kriteria 4 gagal, dan penyebabnya sudah diuji, bukan dispekulasi (lihat probe di bawah).

## Probe: dari mana penalti PSNR berasal

Diuji pada 60 citra berstrata (10/kelas, seed 42) dengan tiga varian rasio. Ini **analisis**,
bukan pipeline yang dipakai untuk hasil utama:

| Varian | MSE | PSNR | SSIM | PCQI | UIQM | UCIQE | AG | IE | NIQE | out_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. plan apa adanya | 3358,0 | 14,21 | 0,790 | **0,927** | 2,990 | **0,359** | **0,0498** | **7,345** | **4,275** | 0,572 |
| B. rata-rata intensitas disamakan dengan tahap AGW | 2313,0 | 15,42 | 0,812 | 0,861 | 2,972 | 0,299 | 0,0404 | 6,897 | 4,487 | 0,428 |
| C. rasio dilemahkan 60% (`1 + 0,6·(r−1)`) | **1917,9** | **16,26** | **0,863** | 0,877 | **3,289** | 0,318 | 0,0394 | 7,166 | 4,341 | 0,517 |

Reference pada sampel yang sama rata-rata **0,446** intensitas. Menyamakan kecerahan (B)
mengembalikan **1,2 dB** PSNR dan +0,022 SSIM; melemahkan rasio 60% (C) mengembalikan
**2,05 dB** PSNR, +0,072 SSIM, dan UIQM 3,29, tetapi AG turun 21% dan PCQI turun 5%.

Kesimpulan probe: penalti full-reference **bukan bug** melainkan konsekuensi langsung dari
kekuatan regangan persentil yang dipakai plan. Kalau nanti dibutuhkan kompromi
FR-vs-kontras, tuasnya adalah pengali kekuatan rasio (varian C), bukan mengubah AGW/σ.
Varian itu belum masuk pipeline resmi karena plan menetapkan rasio penuh.

## Waktu proses

| Tahap | 550×363 | 800×450 | 1280×720 |
|---|---:|---:|---:|
| AGW + MSR (algoritma) | 0,29 s | 0,44 s | 1,06 s |
| 9 metrik (`metrics.py`) | 0,94 s | 1,58 s | 4,35 s |
| **total per citra (1 proses)** | **1,23 s** | **2,02 s** | **5,41 s** |

Run penuh dengan 8 shard paralel selesai **27,3 menit** (11.31–11.58). Perhitungan 9 metrik
tetap mendominasi; dengan 8 proses pada 6 inti fisik, tiap shard mencatat 14,5 s/citra
(wall) untuk 111 citra. Biaya konvolusi FFT tidak bergantung pada σ, sehingga σ = 250 tidak
menambah waktu berarti.

## Penyimpangan sadar dari plan

| # | Plan menuliskan | Yang dikerjakan | Alasan |
|---|---|---|---|
| 1 | `ln(V + ε)` tanpa nilai ε | `ε = 1e-6` pada skala [0,1]; ekor distribusi ditangani regangan persentil 1% | nilai ε tidak dispesifikasi; 1e-6 cukup mencegah `log(0)` tanpa menggeser medan MSR |
| 2 | Tidak ada aturan untuk rentang persentil yang menyusut | bila `p99 − p1 < ε`, intensitas dibiarkan (rasio = 1) | citra nyaris seragam tidak punya informasi untuk diregangkan; memaksa 0,5 akan mengubah kecerahan tanpa alasan |
| 3 | `m(x,y) = mean(...)` ditulis sebagai peta | `m` skalar (`m = mean` seluruh peta) | mengikuti Eq. 6 dan implementasi `AGW.py` repo; dibuktikan identik (galat 0,0) |
| 4 | Runner: `--limit/--offset/--summary/--shards/--suffix/--merge` | ditambah `--compare` | kebutuhan Fase 5 (komparasi head-to-head) dijadikan perintah yang reproducible |

Formulasi, parameter default (`λ = 0,75`, `L = 10`, `γ = 1`, `σ = {15, 80, 250}`,
`w = 1/3`, `p = 1%`), dan alur evaluasi tidak diubah.

## Keterbatasan

1. **Pencahayaan berlebih.** Keluaran 1,30× lebih terang dari reference; 115/886 citra
   berakhir dengan rata-rata > 0,7, dan pada sampel 60 citra clip rata-rata 8,9% (maksimum
   69%). Ini penyebab utama penalti PSNR/SSIM dan terlihat pada montase (mis.
   `104_img_mixed`) sebagai langit/air yang memutih.
2. **Pink/magenta pada cast kuat.** `786_img_greencast` dan `927_img_lowlight` menunjukkan
   rona merah muda. Kompensasi kanal merah AGW overshoot saat `Ḡ − R̄` besar, dan tahap
   rasio mempertahankan rasio itu apa adanya (memang tujuannya).
3. **Halo di tepi berkontras tinggi.** Tampak pada `104_img_mixed` dan `927_img_lowlight`:
   ciri Retinex (selisih log terhadap blur skala besar), bukan bug.
4. **Amplifikasi derau di area gelap-seragam.** Sama seperti MSRCR; 32 citra berakhir
   NIQE > 8 (maksimum 16,22 pada `320_img_bluecast`).
5. **Saturasi turun saat intensitas naik.** UIQM 2,98 dan UCIQE 0,363 mencerminkan warna
   yang lebih netral/pucat; penyesuaian saturasi pasca-proses belum termasuk plan.
6. **Tidak ada studi parameter.** `λ`, `L`, `γ`, dan `σ` memakai nilai paper tanpa sapuan
   sistematis; yang diuji hanya kekuatan rasio (lihat bagian Probe). Menambah tuas kekuatan rasio
   adalah pekerjaan lanjutan yang paling berdampak.
7. **Metrik full-reference menghukum tujuan metode.** Reference UIEB mempertahankan nuansa
   air; AGW-Retinex justru menormalkannya. Untuk paper, ini harus dijelaskan sebagai
   perbedaan tujuan, bukan semata kekalahan kualitas.

## Reproduksi

```bash
python3 src/Metode/AGW_Retinex.py              # uji mandiri
python3 src/Metode/agw_retinex_eval.py --limit 25   # smoke test (akhiran opsional --suffix)
python3 src/Metode/agw_retinex_eval.py         # jalan penuh, resume dari CSV yang ada
python3 src/Metode/agw_retinex_eval.py --summary    # ringkasan + grafik + montase
python3 src/Metode/agw_retinex_eval.py --compare    # tabel 7 metode + menang per citra
```

Jalan paralel 8 proses seperti pada laporan ini:

```bash
for i in 0 1 2 3 4 5 6 7; do
  python3 src/Metode/agw_retinex_eval.py --shards 8 --shard $i --suffix _s$i &
done; wait
python3 src/Metode/agw_retinex_eval.py --merge _s0 _s1 _s2 _s3 _s4 _s5 _s6 _s7
```

Kode dan luaran:

| Path | Isi |
|---|---|
| `src/Metode/AGW_Retinex.py` | algoritma hibrida (NumPy murni) |
| `src/Metode/agw_retinex_eval.py` | runner evaluasi, ringkasan, grafik, komparasi |
| `Dataset/hasil/agw_retinex/` | 886 PNG hasil |
| `Dataset/hasil/metrik_agw_retinex.csv` | 886 baris × 19 kolom |
| `Dataset/hasil/ringkasan_metrik_agw_retinex.csv` | agregat per kelas + total |
| `Dataset/hasil/grafik_metrik_agw_retinex.png` | grid 3×3 metrik |
| `Dataset/hasil/contoh_hasil_agw_retinex.png` | montase per kelas |
| `Dataset/hasil/komparasi_metode.csv` | agregat 7 metode |
| `Dataset/hasil/komparasi_menang_per_citra.csv` | hitungan menang per citra |
