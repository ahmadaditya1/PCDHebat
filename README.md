# Eksperimen peningkatan citra bawah air

## Metode untuk paper

| Metode | Jenis | Implementasi | Hasil evaluasi |
|---|---|---|---|
| AGW-DWT | Hybrid, urutan AGW lalu 2D DWT Haar | `src/Metode/AGW_DWT.py` | `Dataset/hasil/metrik_agw_dwt.csv` |
| AGW | Single, lambda 0,75 | `src/Metode/AGW.py` | `Dataset/hasil/metrik_agw.csv` |
| MSRCR | Single, Multi-Scale Retinex with Color Restoration | `src/Metode/MSRCR.py` | `Dataset/hasil/metrik_msrcr.csv` |
| 2D DWT-Haar | Single | `src/Metode/DWT.py` | `Dataset/hasil/metrik_dwt.csv` |
| ARW-UIE | Hybrid, AGW + MSR + DWT + pyramidal fusion | `src/Metode/ARW_UIE.py` | `Dataset/hasil/metrik_arw_uie.csv` |

MSRCR adalah varian Retinex yang dievaluasi sebagai metode tunggal. Nama
“DWT+AGW” merujuk pada kombinasi AGW-DWT di atas; urutan DWT lalu AGW belum
dievaluasi oleh implementasi ini.

## Status pemeriksaan 2 Desember 2026

Kelima metode memiliki 886 baris unik untuk kumpulan nama citra yang sama,
886 gambar keluaran yang dirujuk CSV tersedia per metode, dan sembilan metrik
utama seluruhnya bernilai finite. Dataset mentah dan pelabelan tetap disimpan.

Kode, hasil, dan dokumen khusus SGW, CLAHE-HSI, AGW-Retinex, Retinex-DWT,
serta hasil varian AGW lambda 0,50 telah dihapus dari versi kerja. Ablasi
AGW-DWT tetap disimpan karena berkaitan dengan metode paper.

Dokumen implementasi metode terpilih masih memuat catatan eksperimen historis,
termasuk perbandingan dengan metode yang telah dihapus. Daftar aktif untuk paper
adalah tabel di atas; gunakan CSV komparasi terbaru, bukan tabel historis tersebut.

## Komparasi

```sh
python src/Metode/komparasi.py
```

Menghasilkan `Dataset/hasil/komparasi_metode.csv` untuk lima metode dan
`Dataset/hasil/komparasi_menang_per_citra.csv` dengan AGW sebagai baseline.
Baseline dapat dipilih dengan `--baseline agw_dwt`, `agw`, `msrcr`, `dwt`,
atau `arw_uie`. Komparasi CSV hanya membutuhkan pustaka standar Python.
Algoritma peningkatan citra membutuhkan NumPy dan Pillow.

Pada pemeriksaan ini, sintaks seluruh berkas Python dan regenerasi komparasi
lulus. Algoritma tidak dijalankan ulang karena Python yang tersedia belum
memiliki NumPy; status eksperimen di atas berdasarkan artefak hasil tersimpan.
