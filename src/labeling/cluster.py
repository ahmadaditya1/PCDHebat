"""K-Means untuk label degradasi."""
import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans

AXES = ["red_loss", "hue_g_over_b", "brightness", "contrast", "avg_gradient"]

PROTOTYPES = {
    "green_cast":        [0.80, 0.85, 0.50, 0.50, 0.50],
    "blue_cast":         [0.80, 0.15, 0.50, 0.50, 0.50],
    "low_illumination":  [0.40, 0.50, 0.05, 0.25, 0.40],
    "hazy_low_contrast": [0.40, 0.50, 0.55, 0.05, 0.10],
    "mixed":             [0.95, 0.50, 0.25, 0.15, 0.20],
    "mild":              [0.20, 0.50, 0.60, 0.75, 0.75],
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
    dist = km.transform(U).min(axis=1)
    return labels, km.cluster_centers_, dist
