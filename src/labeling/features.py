"""Ekstraksi 5 fitur degradasi per citra."""
import cv2
import numpy as np

FEATURES = ["ratio_rg", "ratio_rb", "brightness", "contrast", "avg_gradient"]
MAX_SIDE = 512
EPS = 1e-6


def load_rgb(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0


def average_gradient(f):
    dx = f[:-1, :-1] - f[1:, :-1]
    dy = f[:-1, :-1] - f[:-1, 1:]
    return float(np.mean(np.sqrt((dx ** 2 + dy ** 2) / 2)))


def extract(path):
    rgb = load_rgb(path)
    mu_r, mu_g, mu_b = rgb.reshape(-1, 3).mean(axis=0)
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    return {
        "ratio_rg": mu_r / (mu_g + EPS),
        "ratio_rb": mu_r / (mu_b + EPS),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "avg_gradient": average_gradient(gray),
        "mean_r": mu_r, "mean_g": mu_g, "mean_b": mu_b,
    }
