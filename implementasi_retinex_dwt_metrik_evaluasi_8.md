# Implementasi Retinex-DWT dan Evaluasi 9 Metrik (Tahap 8)

Riwayat pelaksanaan `plan_retinex_dwt.md`, meneruskan catatan tahap `_1.md`--`_7.md`.

## Log pelaksanaan

| Fase | Hasil |
|---|---|
| 0 | Memakai ulang Haar DWT tervalidasi dari `DWT.py` dan Gaussian FFT reflect dari `MSRCR.py`; komputasi hanya NumPy. |
| 1 | Menambahkan `src/Metode/Retinex_DWT.py`; self-test lulus: rekonstruksi DWT `4.44e-16`, galat pelestarian rasio warna `4.44e-16`. |
| 2 | Ablasi 60 citra untuk intensitas+rasio versus per-kanal tersimpan di `ablation_retinex_dwt.csv`. |
| 3--4 | Runner ber-checkpoint/MD5/shard/worker di `retinex_dwt_eval.py` menghasilkan 886 pasangan MD5. |
| 5 | Ringkasan, grafik 3×3, montase, serta tabel komparasi 10 metode diperbarui. |

## Metode

`V=(R+G+B)/3` diproses Multi-Scale Retinex dengan `sigma={15,80,250}`, bobot sama,
dan `epsilon=1e-6`:

`MSR=(1/3) sum_k [log(V+epsilon)-log(G_sigma_k*V+epsilon)]`.

MSR diregangkan persentil 1--99%, lalu Haar 1-level memberi `LL,LH,HL,HH`.
`LL` diregangkan kembali ke skala intensitas; detail memakai Donoho soft-threshold
`tau=(median(abs(HH))/0.6745)sqrt(2 log N)` kemudian gain `1.4`. Output IDWT
direkonstruksi ke RGB dengan `I_out=clip(I*r,0,1)`,
`r=min(V_enh/max(V,1e-3),32)`. Pengaman rasio ini mengikuti temuan tahap 7 dan
mencegah piksel gelap meledak menjadi putih.

## Ablasi (60 citra)

| Varian | Color shift | PSNR | SSIM | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intensitas + rasio (utama) | **0.2574** | **12.879** | **0.760** | **0.749** | 2.415 | **0.458** | 0.0371 | 7.243 | **5.222** |
| Per-kanal | 0.4395 | 12.164 | 0.698 | 0.720 | **2.720** | 0.441 | **0.0423** | **7.289** | 5.822 |

Per-kanal meningkatkan detail dan UIQM, tetapi menggeser warna 71% lebih besar
dan lebih buruk pada PSNR, SSIM, PCQI, UCIQE, serta NIQE. Varian utama karenanya
tetap intensitas+rasio.

## Hasil penuh

Validasi: **886 baris, 886 filename unik, 0 metrik kosong/NaN/inf**. Distribusi:
bluecast 175, greencast 130, hazy 164, lowlight 51, mild 170, mixed 196.

| Kelas | n | PSNR | SSIM | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greencast | 130 | 12.732 | 0.776 | 0.807 | 2.224 | **0.484** | 0.0395 | 7.271 | 5.271 |
| bluecast | 175 | 12.025 | 0.769 | 0.723 | 2.219 | **0.488** | 0.0389 | 7.211 | 5.196 |
| hazy | 164 | **16.549** | **0.812** | 0.818 | **3.023** | 0.399 | 0.0374 | **7.435** | 5.323 |
| lowlight | 51 | 12.108 | 0.711 | 0.727 | 2.611 | 0.475 | 0.0352 | 7.392 | 5.503 |
| mixed | 196 | 12.315 | 0.781 | **0.845** | 2.065 | 0.478 | 0.0301 | 7.059 | 5.182 |
| mild | 170 | 13.857 | 0.747 | 0.679 | 2.882 | 0.424 | **0.0427** | 7.384 | **4.878** |
| **SEMUA** | **886** | **13.387** | **0.773** | **0.771** | **2.484** | **0.456** | **0.0373** | **7.271** | **5.184** |

MSE dan NIQE lebih kecil lebih baik; metrik lainnya lebih besar lebih baik.

## Komparasi agregat

| Metode | PSNR | SSIM | PCQI | UIQM | UCIQE | AG | IE | NIQE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGW | 16.973 | 0.827 | 0.672 | **5.505** | 0.341 | 0.025 | 6.913 | **5.118** |
| CLAHE-HSI | 16.684 | **0.880** | **0.976** | 3.754 | 0.431 | **0.044** | 7.411 | 4.292 |
| MSRCR | 15.027 | 0.796 | 0.841 | 2.990 | 0.419 | 0.042 | 7.332 | 4.544 |
| DWT-Haar | **21.063** | 0.875 | 0.735 | 4.140 | **0.511** | 0.027 | 7.540 | 5.703 |
| AGW-Retinex | 14.185 | 0.796 | 0.917 | 2.982 | 0.363 | **0.046** | 7.305 | 4.353 |
| AGW-DWT | 18.283 | 0.865 | 0.797 | 3.138 | 0.363 | 0.033 | **7.630** | 5.562 |
| ARW-UIE | 14.171 | 0.727 | 0.556 | 3.320 | 0.257 | 0.028 | 6.693 | 5.168 |
| **Retinex-DWT** | **13.387** | **0.773** | **0.771** | **2.484** | **0.456** | **0.037** | **7.271** | **5.184** |

## Analisis

1. DWT mengurangi dampak Retinex pada varian utama: dibanding per-kanal, fidelity,
   PCQI, UCIQE, dan NIQE membaik sambil menahan pergeseran warna.
2. Ini bukan peningkatan terhadap baseline: DWT murni tetap unggul kuat pada PSNR
   (+7.68 dB), SSIM, UIQM, dan UCIQE. Tahap Retinex plus dua regangan persentil
   menaikkan kontras/detail, namun juga meningkatkan clipping dan galat referensi.
3. `hazy` adalah kelas terbaik (PSNR 16.55, SSIM 0.812), selaras dengan fungsi
   Retinex meratakan iluminasi. `mixed` tertinggi pada PCQI dan `mild` terbaik NIQE.
4. Gain 1.4 dan clipping 1% belum disapu parameter; ini eksperimen lanjutan utama.

## Artefak dan reproduksi

- `Dataset/hasil/metrik_retinex_dwt.csv`
- `Dataset/hasil/ringkasan_metrik_retinex_dwt.csv`
- `Dataset/hasil/ablation_retinex_dwt.csv`
- `Dataset/hasil/grafik_metrik_retinex_dwt.png`
- `Dataset/hasil/contoh_hasil_retinex_dwt.png`
- `Dataset/hasil/retinex_dwt/` (886 PNG)

```bash
python3 src/Metode/Retinex_DWT.py
python3 src/Metode/retinex_dwt_eval.py --ablation
python3 src/Metode/retinex_dwt_eval.py --summary
python3 src/Metode/komparasi.py
```
