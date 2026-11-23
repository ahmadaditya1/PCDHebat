# Implementasi DWT-Haar + Evaluasi 9 Metrik (Tahap 5)

Dokumen ini meneruskan tahap labeling (`_1`), SGW (`_2`), CLAHE-HSI (`_3`), dan MSRCR (`_4`). Pengerjaan: 23 November 2026.

## Hasil

- DWT 2D Haar satu level murni NumPy tersedia di `src/Metode/DWT.py`.
- Uji perfect reconstruction: galat absolut maksimum **4,441e-16** (< `1e-12`).
- Runner `src/Metode/dwt_eval.py` mengevaluasi **886/886** pasangan UIEB; seluruh pairing MD5 dan tidak ada NaN/inf pada sembilan metrik.
- Agregat `SEMUA`: PSNR **21,06286 dB**, SSIM **0,87468**, PCQI **0,73535**, UIQM **4,14042**, UCIQE **0,51136**, AG **0,02691**, IE **7,53994**, NIQE **5,70307**.

| Artefak | Hasil |
|---|---|
| `Dataset/hasil/DWT/` | 886 PNG enhancement |
| `Dataset/hasil/metrik_dwt.csv` | 886 baris metrik per citra |
| `Dataset/hasil/ringkasan_metrik_dwt.csv` | mean, median, std per kelas/total |
| `Dataset/hasil/grafik_metrik_dwt.png` | grid 3×3 metrik |
| `Dataset/hasil/contoh_hasil_dwt.png` | input–DWT–reference per kelas |

## Metode

Untuk blok `(a,b;c,d)`: `LL=(a+b+c+d)/2`, `LH=(a+b-c-d)/2`, `HL=(a-b+c-d)/2`, dan `HH=(a-b-c+d)/2`. LL diregangkan per kanal memakai persentil 1–99. Detail memakai soft-threshold Donoho, `sigma=median(|HH|)/0,6745`, `T=sigma sqrt(2 ln(MN))`, lalu gain 1,4. IDWT membangun kembali citra dan output dipotong ke `[0,1]`. Dimensi ganjil di-pad `edge` internal dan dicrop kembali.

## Validasi pelaksanaan

| Langkah | Hasil |
|---|---|
| Self-test | lolos; PR `4,441e-16` |
| Enam sampel | 100 bluecast, 539 greencast, 101 hazy, 755 lowlight, 10139 mixed, 116 mild berhasil diproses |
| Smoke test | 25 citra, semua 19 kolom CSV terisi |
| Run penuh | 886 citra dan 886 baris CSV |
| Validasi nilai | 0 NaN/inf untuk seluruh metrik |

Saat run penuh ditemukan segfault intermiten di `metrics.rgb_to_lab` pada operasi `lin @ _XYZ_M.T` (build Python 3.13/NumPy lokal). Operasi itu diganti dengan tiga ekspresi perkalian-jumlah yang ekuivalen; evaluasi sesudahnya stabil. Perbaikan ini berlaku untuk semua metode, bukan perubahan formulasi DWT. Run dilanjutkan dari checkpoint CSV dalam batch 50–200 citra.

## Komparasi agregat (SEMUA, n=886)

| Metode | PSNR ↑ | SSIM ↑ | PCQI ↑ | UIQM ↑ | UCIQE ↑ | AG ↑ | IE ↑ | NIQE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGW | 16,97294 | 0,82669 | 0,67214 | 5,50504 | 0,34064 | 0,02544 | 6,91250 | 5,11801 |
| CLAHE-HSI | 16,68411 | **0,88025** | **0,97603** | 3,75424 | 0,43081 | **0,04418** | 7,41105 | **4,29165** |
| MSRCR | 15,02695 | 0,79602 | 0,84067 | 2,98969 | 0,41932 | 0,04239 | 7,33183 | 4,54375 |
| DWT-Haar | **21,06286** | 0,87468 | 0,73535 | 4,14042 | **0,51136** | 0,02691 | **7,53994** | 5,70307 |

DWT menang per-citra untuk PSNR pada **592/886** dan UCIQE pada **755/886**. CLAHE tetap unggul di struktur/kontras lokal dan NIQE; hasil ini sejalan dengan penguatan tonal LL DWT dan shrinkage detailnya.

## Penyimpangan sadar dari plan

Hanya Haar level-1 yang divalidasi dan dievaluasi penuh. `--wavelet db2` dan `--level 2` ditolak eksplisit agar tidak menghasilkan klaim transformasi yang belum tervalidasi. Eksperimen db2/multilevel merupakan pekerjaan lanjutan.

## Reproduksi

```bash
python3 src/Metode/DWT.py
python3 src/Metode/dwt_eval.py --limit 25
python3 src/Metode/dwt_eval.py
python3 src/Metode/dwt_eval.py --summary
```
