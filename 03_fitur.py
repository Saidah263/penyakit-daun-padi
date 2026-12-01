"""Hari 3 - hitung fitur untuk semua foto, simpan ke CSV, gambar boxplot."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi

# ===== PARAMETER (sama dengan hari2.py; jangan diubah lagi) =====
SISI_PENDEK = 200
S_MIN = 0.15
V_MIN = 0.15
HUE_MAX = 50
TEPI = 2
MIN_BERCAK = 10      # bercak lebih kecil dari ini (piksel) dianggap derau
# ================================================================

here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
OUT.mkdir(exist_ok=True)

def muat(f):
    im = Image.open(f).convert("RGB")
    w, h = im.size
    k = SISI_PENDEK / min(w, h)
    return im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)

def hitung(kelas, f):
    with Image.open(f) as raw:
        lebar0, tinggi0 = raw.size
    im = muat(f)
    rgb = np.asarray(im).astype(float)
    hsv = np.asarray(im.convert("HSV")).astype(float)
    hue, S, V = hsv[..., 0] / 255 * 360, hsv[..., 1] / 255, hsv[..., 2] / 255

    # --- pisahkan daun (sama dengan hari2.py) ---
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

    # --- buang bercak yang terlalu kecil (derau) ---
    lab, n = ndi.label(lesi)
    if n > 0:
        ukuran = ndi.sum(lesi, lab, range(1, n + 1))
        besar = [i + 1 for i, u in enumerate(ukuran) if u >= MIN_BERCAK]
        lesi = np.isin(lab, besar)
        lab, n = ndi.label(lesi)

    luas_daun = daun.sum()
    sehat = daun & ~lesi
    s = rgb.sum(axis=2) + 1e-6
    exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s       # Excess Green (kehijauan)

    d = {"kelas": kelas, "berkas": f.name, "lebar_asli": lebar0, "tinggi_asli": tinggi0,
         "ukuran_standar": (lebar0, tinggi0) == (3081, 897),
         "persen_lesi": 100 * lesi.sum() / luas_daun,
         "jumlah_bercak": n * 10000 / luas_daun,                    # per 10.000 piksel daun
         "exg_daun": exg[sehat].mean() if sehat.any() else np.nan}
    if n > 0:
        ukur = np.array(ndi.sum(lesi, lab, range(1, n + 1)))
        elong = []
        for i, sl in enumerate(ndi.find_objects(lab)):
            ys, xs = np.nonzero(lab[sl] == i + 1)
            ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))  # nilai eigen, urut naik
            elong.append(np.sqrt((ev[1] + 1 / 12) / (ev[0] + 1 / 12)))
        d.update({"ukuran_bercak": 100 * ukur.mean() / luas_daun,   # % luas daun per bercak
                  "elongasi": np.average(elong, weights=ukur),      # 1 = bulat, besar = memanjang
                  "hue_bercak": hue[lesi].mean(), "S_bercak": S[lesi].mean(), "V_bercak": V[lesi].mean()})
    else:
        d.update({"ukuran_bercak": np.nan, "elongasi": np.nan,
                  "hue_bercak": np.nan, "S_bercak": np.nan, "V_bercak": np.nan})
    return d

# ---- jalankan untuk semua foto ----
baris = []
for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() == ".jpg")
    for f in files:
        baris.append(hitung(folder.name, f))
    if files:
        print(f"selesai: {folder.name} ({len(files)} foto)")

df = pd.DataFrame(baris)
df.to_csv(OUT / "fitur.csv", index=False)

FITUR = {"persen_lesi": "Luas bercak (% daun)", "jumlah_bercak": "Jumlah bercak (per 10.000 px daun)",
         "ukuran_bercak": "Ukuran bercak rata-rata (% daun)", "elongasi": "Elongasi bercak (1 = bulat)",
         "hue_bercak": "Warna bercak: hue (derajat)", "S_bercak": "Warna bercak: saturasi",
         "V_bercak": "Warna bercak: kecerahan", "exg_daun": "ExG daun sehat (kehijauan)"}

print("\n=== Median tiap fitur per penyakit ===")
print(df.groupby("kelas")[list(FITUR)].median().round(2).T.to_string())
print("\n=== Foto tanpa bercak terdeteksi (fitur bercak kosong) ===")
kosong = df[df["ukuran_bercak"].isna()].groupby("kelas").size()
print(kosong.to_string() if len(kosong) else "tidak ada")

# ---- boxplot: 8 fitur x 3 penyakit ----
kelas = list(df["kelas"].unique())
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (kol, judul) in zip(axes.ravel(), FITUR.items()):
    data = [df.loc[df["kelas"] == k, kol].dropna() for k in kelas]
    ax.boxplot(data, showfliers=False)
    for i, y in enumerate(data, start=1):
        ax.scatter(i + rng.normal(0, 0.05, len(y)), y, s=8, alpha=0.5)
    ax.set_xticks(range(1, len(kelas) + 1))
    ax.set_xticklabels([k.replace(" ", "\n", 1) for k in kelas], fontsize=7)
    ax.set_title(judul, fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "hari3_boxplot_fitur.png", dpi=130)
plt.close()
print(f"\nTersimpan: {OUT / 'fitur.csv'} dan {OUT / 'hari3_boxplot_fitur.png'}")