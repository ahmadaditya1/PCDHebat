# Peningkatan Citra Bawah Air (*Underwater Image Enhancement*)

Repositori eksperimen mata kuliah **Pengolahan Citra Digital (PCD)** untuk evaluasi dan perbandingan metode peningkatan citra bawah air pada dataset **UIEB** (886 pasangan citra tervalidasi dari 6 kelas degradasi: `greencast`, `bluecast`, `hazy`, `lowlight`, `mixed`, dan `mild`).

Seluruh algoritma peningkatan citra dan 9 metrik evaluasi (`MSE`, `PSNR`, `SSIM`, `PCQI`, `UIQM`, `UCIQE`, `AG`, `IE`, `NIQE`) diimplementasikan secara manual menggunakan NumPy (Pillow digunakan hanya untuk pembacaan dan penyimpanan citra).

## Metode yang Dievaluasi

| Metode | Jenis | Implementasi | Hasil Evaluasi |
|---|---|---|---|
| **AGW** ($\lambda = 0{,}75$) | Single (Spasial) | `src/Metode/AGW.py` | `Dataset/hasil/metrik_agw.csv` |
| **MSRCR** | Single (Retinex) | `src/Metode/MSRCR.py` | `Dataset/hasil/metrik_msrcr.csv` |
| **2D DWT-Haar** | Single (Frekuensi) | `src/Metode/DWT.py` | `Dataset/hasil/metrik_dwt.csv` |
| **AGW-DWT** | Hybrid (AGW $\rightarrow$ 2D DWT) | `src/Metode/AGW_DWT.py` | `Dataset/hasil/metrik_agw_dwt.csv` |
| **ARW-UIE** | Hybrid (AGW + MSR + DWT + Fusion) | `src/Metode/ARW_UIE.py` | `Dataset/hasil/metrik_arw_uie.csv` |

## Ringkasan Hasil Evaluasi (886 Citra UIEB)

Nilai rata-rata dari `Dataset/hasil/komparasi_metode.csv` (`MSE` dan `NIQE` lebih kecil lebih baik; metrik lainnya lebih besar lebih baik):

| Metode | MSE ↓ | PSNR ↑ | SSIM ↑ | PCQI ↑ | UIQM ↑ | UCIQE ↑ | AG ↑ | IE ↑ | NIQE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AGW-DWT** | 1284.32 | 18.28 | 0.8649 | 0.7965 | 3.1381 | 0.3626 | 0.0325 | **7.6300** | 5.5624 |
| **AGW ($\lambda=0.75$)** | 1811.20 | 16.37 | 0.8386 | 0.6511 | 3.2588 | 0.2514 | 0.0220 | 6.6714 | 4.9703 |
| **MSRCR** | 2700.42 | 15.03 | 0.7960 | **0.8407** | 2.9897 | 0.4193 | **0.0424** | 7.3318 | **4.5438** |
| **DWT-Haar** | **832.73** | **21.06** | **0.8747** | 0.7354 | **4.1404** | **0.5114** | 0.0269 | 7.5399 | 5.7031 |
| **ARW-UIE** | 3191.23 | 14.17 | 0.7275 | 0.5559 | 3.3199 | 0.2565 | 0.0283 | 6.6932 | 5.1679 |

## Struktur Direktori

```text
.
├── Dataset/
│   ├── raw-890/           # Citra mentah UIEB
│   ├── reference-890/     # Citra referensi ground truth
│   ├── manual-890/        # Citra dengan label degradasi terverifikasi
│   ├── labeling/          # Hasil ekstraksi fitur & K-Means clustering
│   └── hasil/             # Citra keluaran, CSV metrik, grafik, dan tabel komparasi
├── src/
│   ├── labeling/          # Ekstraksi fitur & pelabelan K-Means
│   └── Metode/            # 5 algoritma UIE, runner evaluasi, metrik, & komparasi
├── Referensi Paper/       # Paper rujukan utama
├── requirements.txt
└── README.md
```

## Cara Menjalankan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Uji Mandiri Algoritma
```bash
python src/Metode/AGW.py
python src/Metode/MSRCR.py
python src/Metode/DWT.py
python src/Metode/AGW_DWT.py
python src/Metode/ARW_UIE.py
```

### 3. Evaluasi & Komparasi Antar-Metode
```bash
python src/Metode/komparasi.py
```
Menghasilkan `Dataset/hasil/komparasi_metode.csv` dan `Dataset/hasil/komparasi_menang_per_citra.csv` (baseline default `agw`, dapat diganti melalui `--baseline agw_dwt|agw|msrcr|dwt|arw_uie`).
