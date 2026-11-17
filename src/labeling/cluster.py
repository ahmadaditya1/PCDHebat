"""K-Means untuk label degradasi.

Ruang fitur:
1. Rasio R/G dan R/B diubah ke log (atenuasi Beer-Lambert eksponensial,
   jadi log-rasio sebanding dengan selisih koefisien atenuasi x jarak).
2. Karena log(R/G) dan log(R/B) berkorelasi ~0.96, keduanya dirotasi menjadi
   - red_loss = -(log R/G + log R/B)/2   (seberapa kuat merah teratenuasi)
   - hue      =  log R/B - log R/G = log G/B  (>0 hijau, <0 biru)
   Tanpa rotasi, arah hijau-vs-biru hampir tak terlihat oleh jarak Euclidean.
3. Tiap sumbu diubah ke peringkat persentil [0,1] agar tahan outlier dan
   skala antar-fitur setara.

K = 6: lima kelas degradasi + satu cluster "mild" (degradasi ringan).
Dengan K = 5, citra yang relatif bersih (~20% UIEB) terpaksa masuk ke salah
satu kelas dan menarik centroidnya keluar dari maknanya.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans

AXES = ["red_loss", "hue_g_over_b", "brightness", "contrast", "avg_gradient"]

# Centroid awal di ruang persentil, urutan sumbu = AXES
PROTOTYPES = {
    "green_cast":        [0.80, 0.85, 0.50, 0.50, 0.50],  # merah hilang, G > B
    "blue_cast":         [0.80, 0.15, 0.50, 0.50, 0.50],  # merah hilang, B > G
    "low_illumination":  [0.40, 0.50, 0.05, 0.25, 0.40],  # sangat gelap, kontras rendah
    "hazy_low_contrast": [0.40, 0.50, 0.55, 0.05, 0.10],  # terang sedang, std & AG sangat rendah
    "mixed":             [0.95, 0.50, 0.25, 0.15, 0.20],  # cast ekstrem + gelap/kontras rendah
    "mild":              [0.20, 0.50, 0.60, 0.75, 0.75],  # degradasi ringan
}
CLASSES = list(PROTOTYPES)


def to_space(F):
    """F: [n, 5] = ratio_rg, ratio_rb, brightness, contrast, avg_gradient."""
    lrg, lrb = np.log(F[:, 0] + 0.02), np.log(F[:, 1] + 0.02)
    A = np.column_stack([-(lrg + lrb) / 2, lrb - lrg, F[:, 2], F[:, 3], F[:, 4]])
    return np.column_stack([(rankdata(a) - 0.5) / len(a) for a in A.T])


def run(F):
    U = to_space(F)
    km = KMeans(n_clusters=len(CLASSES), init=np.array(list(PROTOTYPES.values())),
                n_init=1).fit(U)
    labels = [CLASSES[k] for k in km.labels_]
    dist = km.transform(U).min(axis=1)  # jarak ke centroid sendiri
    return labels, km.cluster_centers_, dist
