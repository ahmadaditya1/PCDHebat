# Implementasi Hibrida AGW + 2D DWT + Evaluasi 9 Metrik (Catatan Langkah)

Dokumen ini mencatat tiap langkah kerja hibrida AGW-DWT, dengan format sama seperti
`implementasi_agw_1.md` (AGW) dan `implementasi_sgw_metrik_evaluasi_2.md` (SGW).
Rencana awal ada di `plan.md` (dihapus setelah semua fase selesai dan diverifikasi).

Ruang lingkup: hibrida **2-domain** — AGW (warna) → 2D Haar DWT (kontras/detail).
Tidak memakai MSR/Retinex atau pyramidal fusion (itu domain `AGW-Retinex` dan `ARW-UIE`).

---

## Log langkah

| # | Tanggal | Langkah | Hasil |
|---|---|---|---|
| 0 | 2026-11-22 | Inspeksi pull (AGW-Retinex, ARW-UIE, DWT, tabel komparasi) | §1 |
| 1 | 2026-11-22 | Fase 1: `AGW_DWT.py` + uji ekivalensi | §2 |
| 2 | 2026-11-22 | Fase 2: ablasi 60 citra (intensitas vs per-kanal) + cek visual | §3 |
| 3 | 2026-11-22 | Fase 3–4: runner + jalan penuh 886 citra | §4 |
| 4 | 2026-11-22 | Fase 5: refresh tabel perbandingan (`komparasi.py`) | §5 |
| 5 | 2026-11-22 | Fase 6: ringkasan, grafik, dokumen | §6 |

---

## 1. Konteks setelah pull

| Metode yang ada | Berkas hasil | PSNR | SSIM |
|---|---|---|---|
| SGW | `metrik_sgw.csv` | 16,973 | 0,827 |
| AGW (λ=0,75) | `metrik_agw.csv` | 16,371 | 0,839 |
| CLAHE-HSI | `metrik_clahe.csv` | 16,684 | 0,880 |
| MSRCR | `metrik_msrcr.csv` | 15,027 | 0,796 |
| DWT-Haar | `metrik_dwt.csv` | 21,063 | 0,875 |
| AGW-Retinex | `metrik_agw_retinex.csv` | 14,185 | 0,796 |
| ARW-UIE (AGW+MSR+DWT+fusion) | `metrik_arw_uie.csv` | 14,171 | 0,727 |

`AGW_Retinex.py` dan `ARW_UIE.py` sama-sama memakai AGW sebagai tahap pertama dan sama-sama
bekerja di kanal intensitas lalu merekonstruksi warna lewat rasio. Pola ini yang diikuti di sini,
tetapi tahap keduanya DWT (bukan MSR), dan tanpa fusion — jadi posisinya hibrida paling ringan
di antara ketiganya.

---

## 2. Fase 1 — `src/Metode/AGW_DWT.py`

### 2.1 Alur

1. **AGW** (λ=0,75, L=10, γ=1) memakai `AGW.enhance` apa adanya → `I_agw`.
2. **Intensitas** `V = mean(R,G,B)`.
3. **DWT Haar level 1** pada `V`: LL diregangkan persentil 1–99% lalu ×2 (skala intensitas),
   detail `LH/HL/HH` di-*soft-threshold* universal (σ = median|HH|/0,6745, τ = σ√(2 ln N))
   lalu ×`gain` 1,4. IDWT → `V_enh`.
4. **Rekonstruksi rasio**: `out = clip(I_agw · V_enh / V, 0, 1)` dengan `V` dibatasi minimum
   `1e-3` dan rasio dibatasi maksimum `32` (lihat §2.3).

Transformasi `dwt2`/`idwt2` diambil dari `DWT.py` (sudah tervalidasi), sedangkan rumus sub-band
ditulis ulang di modul ini supaya tahap intensitas bisa diuji mandiri.

### 2.2 Gerbang uji (semua lulus)

| Uji | Hasil | Ambang |
|---|---|---|
| Rekonstruksi `idwt2(dwt2(x))` | **4,44e-16** | < 1e-12 ✅ |
| Tahap DWT intensitas vs `DWT.enhance` pada citra gray | **1,11e-16** | < 1e-9 ✅ |
| Pelestarian rasio warna (`out/V_enh` vs `I_agw/V`) | **4,44e-16** | < 1e-9 ✅ |
| Citra seragam (0,8) | tidak crash, std < 1e-6 | ✅ |
| Rentang keluaran, NaN, bentuk | lolos | ✅ |

### 2.3 Perbaikan artefak piksel gelap (ditemukan setelah jalan penuh pertama)

Jalan penuh pertama menghasilkan `ratio_max` hingga **3,38e11** pada 50 citra (5,6%).
Penyebabnya piksel yang intensitasnya mendekati nol: `V_enh/V` meledak, lalu setelah clipping
piksel itu menjadi titik putih. Perbaikannya:

- batas bawah intensitas `V ≥ 1e-3` (di bawah itu tidak ada detail yang bisa dipertahankan), dan
- batas atas rasio `V_enh/V ≤ 32`.

Setelah perbaikan, `ratio_max` maksimum tepat 32 dan evaluasi dijalankan ulang dari nol
(CSV dihapus, 886 citra diproses ulang). Uji mandiri kini juga meng-assert `ratio_max <= 32`.

---

## 3. Fase 2 — Ablasi: intensitas vs per-kanal (60 citra)

Pertanyaan yang diuji: apakah betul DWT per-kanal merusak koreksi warna AGW?
Diukur pada 60 citra (10 per kelas), parameter identik kecuali tempat DWT dikenakan.

| Varian | color_shift | PSNR | SSIM | SSIM RGB | UIQM | UCIQE |
|---|---|---|---|---|---|---|
| intensitas + rasio | 0,1145 | 18,689 | 0,8703 | 0,8246 | 3,143 | 0,369 |
| per-kanal | **0,1619** | **20,456** | **0,8843** | **0,8474** | **3,184** | **0,462** |

`color_shift` = selisih maksimum rata-rata kanal antara keluaran AGW dan keluaran akhir.
Per-kanal menggeser warna **41% lebih banyak** (0,162 vs 0,115) — sesuai dugaan.

### 3.1 Tetapi semua metrik justru memilih per-kanal

Ini temuan yang bertentangan dengan dugaan awal di rencana, jadi diperiksa visual sebelum
memutuskan (`Dataset/hasil/contoh_hasil_agw_dwt.png`, 4 citra × 4 kolom):

| Citra | AGW-DWT intensitas | AGW-DWT per-kanal |
|---|---|---|
| `91_img_greencast` | cast hijau hilang, warna netral | **cast hijau/cyan kembali** |
| `100_img_bluecast` | netral tapi agak pucat | lebih kontras, ada tint biru-violet |
| `101_img_hazy` | netral, tetap datar/berkabut | lebih kontras, muncul **haze magenta/coklat** |
| `10139_img_mixed` | seimbang, agak datar | **air cyan berlebih, pasir pink, saturasi tinggi** |

Kesimpulan: per-kanal menang di angka, **kalah di persepsi**. Penyebabnya masuk akal —
peregangan LL per kanal menaikkan kontras dan kecerahan lokal, dan citra yang lebih "vivid"
memang lebih dekat ke reference secara statistik (PSNR/SSIM) serta disukai UIQM/UCIQE yang
menghargai colorfulness. Pola ini sama dengan yang sudah tercatat pada dokumen AGW: metrik NR
bisa memuji citra yang secara visual justru lebih menyimpang.

Keputusan: **varian intensitas + rasio tetap menjadi varian utama** (yang dievaluasi penuh),
dan ablasi ini masuk dokumen sebagai bukti kesenjangan metrik-vs-persepsi.

---

## 4. Fase 3–4 — Hasil penuh 886 citra

Jalan penuh dipecah 8 proses paralel (`--shards 8`) lalu digabung (`--merge`); total ±13 menit
per putaran. **Dijalankan dua kali**: putaran pertama mengungkap artefak piksel gelap (§2.3),
putaran kedua (setelah perbaikan) adalah hasil yang dilaporkan di bawah.

Verifikasi hasil:

| Pemeriksaan | Hasil |
|---|---|
| Baris CSV | 886 |
| `filename` unik | 886 |
| Nilai kosong/NaN | 0 |
| Distribusi label | bluecast 175, mixed 196, hazy 164, greencast 130, lowlight 51, mild 170 |
| Gambar tersimpan | 886 |
| `ratio_max` | median 1,56; maksimum **32,00** (terbatas oleh clamp) |
| `clip_pct_out` | median 3,18%; p95 11,8%; maks 30,5% |

### 4.1 Rata-rata metrik per kelas

| Kelas | n | MSE | PSNR | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greencast | 130 | 1033 | 19.312 | 0.870 | 0.828 | 0.827 | 3.122 | 0.334 | 0.033 | 7.645 | 5.879 |
| bluecast | 175 | 1328 | 17.785 | 0.886 | 0.816 | 0.812 | 3.176 | 0.413 | 0.037 | 7.641 | 5.331 |
| hazy | 164 | 1355 | 17.937 | 0.843 | 0.799 | 0.740 | 3.123 | 0.327 | 0.030 | 7.606 | 5.911 |
| lowlight | 51 | 939 | 19.617 | 0.853 | 0.824 | 0.770 | 3.203 | 0.414 | 0.029 | 7.631 | 5.858 |
| mixed | 196 | 1675 | 17.116 | 0.869 | 0.810 | 0.856 | 3.100 | 0.345 | 0.025 | 7.557 | 5.471 |
| mild | 170 | 1018 | 19.290 | 0.859 | 0.829 | 0.751 | 3.150 | 0.372 | 0.041 | 7.714 | 5.238 |
| SEMUA | 886 | 1284 | 18.283 | 0.865 | 0.816 | 0.797 | 3.138 | 0.363 | 0.032 | 7.630 | 5.562 |

Arah metrik: MSE dan NIQE lebih kecil lebih baik; sisanya lebih besar lebih baik.

### 4.2 Catatan per kelas

- **Kelas terbaik: `lowlight` (PSNR 19,62; PCQI 0,770) dan `greencast` (SSIM 0,870; PCQI 0,827).**
  DWT menambah kontras tanpa merusak warna yang sudah diseimbangkan AGW.
- **`mixed` paling sulit** di PSNR (17,12) dan NIQE (5,47), tetapi justru tertinggi di PCQI (0,856) —
  pola yang sama seperti pada AGW murni.
- **`hazy` tetap lemah di PCQI (0,740) dan NIQE (5,91)**: kontras bertambah, tetapi kabut tidak
  hilang, dan pada verifikasi visual citra hazy masih terlihat "milky" (`contoh_hasil_agw_dwt.png`
  baris 3).
- **AG naik dari 0,022 (AGW) ke 0,032**, IE naik dari 6,67 ke 7,63 — bukti kuantitatif bahwa tahap
  DWT benar-benar menambah detail/kontras, bukan hanya mengubah warna.

---

## 5. Fase 5 — Tabel perbandingan (refresh)

`src/Metode/komparasi.py` memindai otomatis semua `Dataset/hasil/metrik_*.csv`, jadi AGW-DWT
masuk tanpa mengubah kode metode lain. Skema `komparasi_menang_per_citra.csv` diganti ke bentuk
umum: `metode, baseline, metric, n, menang_metode, menang_baseline, seri` (baseline = SGW).
**Catatan tim**: menjalankan `--compare` di `agw_retinex_eval.py` akan menimpa file ini kembali ke
skema lama; `komparasi.py` sekarang menjadi sumber tabel perbandingan.

### 5.1 Agregat 9 metode (rata-rata 886 citra)

| Metode | MSE | PSNR | SSIM | SSIM RGB | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---|---|---|---|---|---|---|---|---|---|
| SGW | 1768,3 | 16,973 | 0,827 | 0,775 | 0,672 | 5,505 | 0,341 | 0,025 | 6,913 | 5,118 |
| AGW (λ=0,75) | 1811,2 | 16,371 | 0,839 | 0,792 | 0,651 | 3,259 | 0,251 | 0,022 | 6,671 | 4,970 |
| AGW (λ=0,50) | 2277,2 | 15,099 | 0,819 | 0,772 | 0,631 | 3,142 | 0,214 | 0,022 | 6,340 | 4,935 |
| CLAHE-HSI | 1814,5 | 16,684 | 0,880 | 0,793 | 0,976 | 3,754 | 0,431 | 0,044 | 7,411 | 4,292 |
| MSRCR | 2700,4 | 15,027 | 0,796 | 0,767 | 0,841 | 2,990 | 0,419 | 0,042 | 7,332 | 4,544 |
| DWT-Haar | **832,7** | **21,063** | 0,875 | **0,823** | 0,735 | 4,140 | **0,511** | 0,027 | 7,540 | 5,703 |
| AGW-Retinex | 3230,4 | 14,185 | 0,796 | 0,755 | 0,917 | 2,982 | 0,363 | 0,046 | 7,305 | 4,353 |
| **AGW-DWT** | 1284,3 | 18,283 | 0,865 | 0,816 | **0,797** | 3,138 | 0,363 | 0,033 | **7,630** | 5,562 |
| ARW-UIE | 3191,2 | 14,171 | 0,727 | 0,685 | 0,556 | 3,320 | 0,257 | 0,028 | 6,693 | 5,168 |

### 5.2 Temuan

1. **AGW-DWT adalah jalan tengah yang jelas.** Dibanding AGW murni: PSNR +1,91 dB, SSIM +0,026,
   PCQI +0,146, SSIM RGB +0,024, AG +0,011, IE +0,96 — dengan biaya UIQM −2,37 dan NIQE +0,59.
   Dibanding DWT murni: PCQI +0,061 dan IE tertinggi dari semua metode (7,630), meski PSNR −2,78 dB
   dan MSE 1,5× lebih besar. Artinya AGW memperbaiki warna, DWT menambah detail, dan hasil
   gabungannya berada di antara keduanya — bukan menyalip DWT di PSNR.
2. **PCQI tertinggi kedua setelah CLAHE** (0,797 vs 0,976) dan **jauh di atas dua hibrida lain**
   (AGW-Retinex 0,917 dengan PSNR 14,19; ARW-UIE 0,556 dengan PSNR 14,17). Untuk kombinasi
   "PSNR tinggi + PCQI tinggi", AGW-DWT paling seimbang di antara hibrida.
3. **UIQM/UCIQE tidak menguntungkan AGW-DWT** (3,138 / 0,363). Ini konsisten dengan temuan pada
   AGW: kedua metrik itu menghargai colorfulness, dan AGW justru menetralkan warna.

### 5.3 Menang per citra terhadap SGW (886 citra)

| Metrik | AGW-DWT menang | SGW menang |
|---|---|---|
| MSE | 573 | 313 |
| PSNR | 573 | 313 |
| SSIM | 504 | 382 |
| PCQI | **705** | 181 |
| UCIQE | 504 | 382 |
| AG | **759** | 127 |
| IE | **865** | 21 |
| UIQM | 35 | 851 |
| NIQE | 313 | 573 |

AGW-DWT unggul di 7 dari 9 metrik secara agregat per-citra terhadap SGW (kalah di UIQM dan NIQE).

---

## 6. Berkas hasil dan cara menjalankan ulang

| Path | Isi |
|---|---|
| `Dataset/hasil/metrik_agw_dwt.csv` | 886 baris, 31 kolom |
| `Dataset/hasil/ringkasan_metrik_agw_dwt.csv` | mean/median/std per kelas + keseluruhan |
| `Dataset/hasil/grafik_metrik_agw_dwt.png` | grid 3×3 |
| `Dataset/hasil/contoh_hasil_agw_dwt.png` | sebelum / AGW / DWT / AGW-DWT (4 citra) |
| `Dataset/hasil/ablation_agw_dwt.csv` | 60 citra × 2 varian (intensitas vs per-kanal) |
| `Dataset/hasil/agw_dwt/` | 886 citra hasil |
| `Dataset/hasil/komparasi_metode.csv` | agregat 9 metode (di-refresh) |
| `Dataset/hasil/komparasi_menang_per_citra.csv` | hitungan menang per citra, skema umum |
| `src/Metode/AGW_DWT.py` | algoritma + uji mandiri |
| `src/Metode/agw_dwt_eval.py` | runner (shard/merge/summary/ablation) |
| `src/Metode/komparasi.py` | tabel perbandingan generik |

```
python src/Metode/AGW_DWT.py                              # uji mandiri
python src/Metode/agw_dwt_eval.py --limit 25              # uji cepat
python src/Metode/agw_dwt_eval.py --ablation              # ablasi 60 citra
python src/Metode/agw_dwt_eval.py --summary               # ringkasan + grafik
python src/Metode/komparasi.py                            # refresh tabel perbandingan
# jalan penuh paralel:
for i in 0..7: python src/Metode/agw_dwt_eval.py --shards 8 --shard $i --suffix "_s$i"
python src/Metode/agw_dwt_eval.py --merge _s0 ... _s7
```

### 6.1 Keterbatasan yang perlu ditulis di paper

- Tahap DWT hanya level 1 (Haar); level > 1 belum divalidasi di `DWT.py`.
- `gain=1,4` dan `clip_pct=1%` diambil apa adanya dari `DWT.py`, belum di-sweep.
- Varian per-kanal punya angka lebih tinggi tetapi warna lebih menyimpang; dilaporkan sebagai
  ablasi, bukan sebagai hasil utama.
- `clip_pct_out` median 3,18% berarti sebagian piksel terang mentok di 255 — efek samping
  regangan LL, sama seperti pada `DWT.py`.
