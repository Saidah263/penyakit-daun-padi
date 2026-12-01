"""Hari 1b - apakah foto antar penyakit dibuat dengan cara yang sama? (latar dan resolusi)"""
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"

def jenis_latar(im):
    """Lihat pinggiran foto: terang (latar putih), gelap (latar hitam), atau daun memenuhi bingkai."""
    a = np.asarray(im.convert("RGB")).astype(float).mean(axis=2)   # kecerahan 0-255
    h, w = a.shape
    b = max(2, int(0.03 * min(h, w)))
    pinggir = np.concatenate([a[:b].ravel(), a[-b:].ravel(), a[:, :b].ravel(), a[:, -b:].ravel()])
    if (pinggir < 50).mean() > 0.25:
        return "latar gelap"
    if (pinggir > 190).mean() > 0.25:
        return "latar terang"
    return "daun memenuhi bingkai"

for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
    files = [f for f in folder.rglob("*") if f.suffix.lower() == ".jpg"]
    if not files:
        continue
    latar, ukuran = Counter(), []
    for f in files:
        with Image.open(f) as im:
            latar[jenis_latar(im)] += 1
            ukuran.append(im.size)
    lebar = np.array([s[0] for s in ukuran])
    print(f"\n=== {folder.name} ({len(files)} foto) ===")
    print("Latar     :", dict(latar))
    print(f"Lebar     : median {int(np.median(lebar))} px | <1000: {(lebar < 1000).sum()}, "
          f"1000-2000: {((lebar >= 1000) & (lebar <= 2000)).sum()}, >2000: {(lebar > 2000).sum()}")
    print("Ukuran terbanyak:", Counter(ukuran).most_common(3))