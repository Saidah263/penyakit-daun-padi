"""Hari 2 - pisahkan daun dari latar, tandai bercak, periksa dengan mata."""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi

# ===== PARAMETER (ubah setelah melihat gambar hasil) =====
SISI_PENDEK = 200   # semua foto diperkecil/diperbesar agar sisi terpendek = 200 px
S_MIN = 0.15        # saturasi di bawah ini = latar pucat (putih/krem)
V_MIN = 0.15        # kecerahan di bawah ini = latar gelap (hitam)
HUE_MAX = 50        # derajat warna (0-360): di bawah ini = cokelat/jerami = bercak
TEPI = 2            # piksel tepi daun yang diabaikan (warna tepi bercampur dengan latar)
# =========================================================

here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
OUT.mkdir(exist_ok=True)

def muat(f):
    im = Image.open(f).convert("RGB")
    w, h = im.size
    k = SISI_PENDEK / min(w, h)
    return im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)

def segmentasi(im):
    hsv = np.asarray(im.convert("HSV")).astype(float)
    hue = hsv[..., 0] / 255 * 360                        # sudut warna 0-360 derajat
    S, V = hsv[..., 1] / 255, hsv[..., 2] / 255
    daun = ~((S < S_MIN) | (V < V_MIN))                  # bukan latar
    p = 6                                                # padding agar tepi foto tidak terkikis
    daun = np.pad(daun, p, mode="edge")
    daun = ndi.binary_opening(daun, iterations=1)        # buang bintik kecil di latar
    daun = ndi.binary_closing(daun, iterations=4)        # tutup celah kecil
    daun = ndi.binary_fill_holes(daun)[p:-p, p:-p]       # isi lubang di dalam daun
    lab, n = ndi.label(daun)
    if n > 0:                                            # ambil bagian terbesar = daun
        luas = ndi.sum(daun, lab, range(1, n + 1))
        daun = lab == (1 + int(np.argmax(luas)))
    inti = ndi.binary_erosion(daun, iterations=TEPI, border_value=1)   # buang pinggiran daun
    lesi = inti & (hue < HUE_MAX)                        # cokelat/jerami = bercak
    return daun, lesi

def kecerahan_pinggir(im):
    a = np.asarray(im).astype(float).mean(axis=2)
    b = 3
    return np.concatenate([a[:b].ravel(), a[-b:].ravel(), a[:, :b].ravel(), a[:, -b:].ravel()]).mean()

# ---- pilih foto contoh: 3 acak per penyakit + 1 foto berlatar paling gelap ----
foto = {}
for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() == ".jpg")
    if files:
        foto[folder.name] = files

# ---- pilih otomatis 6 foto dengan luas bercak terbesar (dari hasil/fitur.csv) ----
df = pd.read_csv(OUT / "fitur.csv")
atas = df.nlargest(6, "persen_lesi")
peta = {(k, f.name): f for k, files in foto.items() for f in files}
contoh = [(r.kelas, peta[(r.kelas, r.berkas)]) for r in atas.itertuples() if (r.kelas, r.berkas) in peta]
if not contoh:
    raise SystemExit("fitur.csv tidak ditemukan atau tidak cocok. Jalankan hari3.py dulu.")

# ---- gambar: asli | daun | bercak ----
fig, axes = plt.subplots(len(contoh), 3, figsize=(13, 2.3 * len(contoh)))
print(f"{'penyakit':<24}{'berkas':<18}{'daun (% foto)':>14}{'bercak (% daun)':>17}")
for i, (k, f) in enumerate(contoh):
    im = muat(f)
    daun, lesi = segmentasi(im)
    arr = np.asarray(im).copy()
    hanya_daun = arr.copy(); hanya_daun[~daun] = (255, 255, 255)
    tanda = arr.copy(); tanda[lesi] = (255, 0, 0)
    for ax, gbr, judul in zip(axes[i], [arr, hanya_daun, tanda], ["asli", "daun terpisah", "bercak (merah)"]):
        ax.imshow(gbr); ax.axis("off")
        ax.set_title(f"{k} - {judul}", fontsize=8)
    pd_ = 100 * daun.mean()
    pl_ = 100 * lesi.sum() / max(1, daun.sum())
    print(f"{k:<24}{f.name:<18}{pd_:>13.1f}%{pl_:>16.1f}%")
plt.tight_layout()
plt.savefig(OUT / "hari2_segmentasi.png", dpi=130)
plt.close()
print(f"\nGambar tersimpan di: {OUT / 'hari2_segmentasi.png'}")