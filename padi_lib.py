"""Ekstraksi fitur untuk satu foto daun padi (sama persis dengan hari3.py)."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

# ===== PARAMETER (sama dengan hari2.py / hari3.py; jangan diubah) =====
SISI_PENDEK = 200
S_MIN = 0.15
V_MIN = 0.15
HUE_MAX = 50
TEPI = 2
MIN_BERCAK = 10
# ======================================================================
FITUR = ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi", "S_bercak", "V_bercak", "exg_daun"]
LOG = ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi"]   # fitur yang di-log1p sebelum model

def muat(f):
    im = Image.open(f).convert("RGB")
    w, h = im.size
    k = SISI_PENDEK / min(w, h)
    return im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)

def ekstrak_fitur(f):
    """Mengembalikan dict 7 fitur + 'persen_daun' (luas daun terhadap foto, untuk pemeriksaan)."""
    im = muat(Path(f))
    rgb = np.asarray(im).astype(float)
    hsv = np.asarray(im.convert("HSV")).astype(float)
    hue, S, V = hsv[..., 0] / 255 * 360, hsv[..., 1] / 255, hsv[..., 2] / 255

    daun = ~((S < S_MIN) | (V < V_MIN))
    p = 6
    daun = np.pad(daun, p, mode="edge")
    daun = ndi.binary_opening(daun, iterations=1)
    daun = ndi.binary_closing(daun, iterations=4)
    daun = ndi.binary_fill_holes(daun)[p:-p, p:-p]
    lab, n = ndi.label(daun)
    if n > 0:
        luas = ndi.sum(daun, lab, range(1, n + 1))
        daun = lab == (1 + int(np.argmax(luas)))
    inti = ndi.binary_erosion(daun, iterations=TEPI, border_value=1)
    lesi = inti & (hue < HUE_MAX)

    lab, n = ndi.label(lesi)
    if n > 0:
        ukuran = ndi.sum(lesi, lab, range(1, n + 1))
        besar = [i + 1 for i, u in enumerate(ukuran) if u >= MIN_BERCAK]
        lesi = np.isin(lab, besar)
        lab, n = ndi.label(lesi)

    luas_daun = max(1, daun.sum())
    sehat = daun & ~lesi
    s = rgb.sum(axis=2) + 1e-6
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
    d = {"persen_daun": 100 * daun.mean(),
         "persen_lesi": 100 * lesi.sum() / luas_daun,
         "jumlah_bercak": n * 10000 / luas_daun,
         "exg_daun": exg[sehat].mean() if sehat.any() else np.nan}
    if n > 0:
        ukur = np.array(ndi.sum(lesi, lab, range(1, n + 1)))
        elong = []
        for i, sl in enumerate(ndi.find_objects(lab)):
            ys, xs = np.nonzero(lab[sl] == i + 1)
            ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
            elong.append(np.sqrt((ev[1] + 1 / 12) / (ev[0] + 1 / 12)))
        d.update({"ukuran_bercak": 100 * ukur.mean() / luas_daun, "elongasi": np.average(elong, weights=ukur),
                  "S_bercak": S[lesi].mean(), "V_bercak": V[lesi].mean()})
    else:
        d.update({"ukuran_bercak": np.nan, "elongasi": np.nan, "S_bercak": np.nan, "V_bercak": np.nan})
    return d