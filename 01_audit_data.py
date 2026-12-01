"""Hari 1 - audit data dan grafik dasar (padi)."""
from pathlib import Path
import hashlib
import random
import matplotlib.pyplot as plt
from PIL import Image

# --- lokasi folder (jalan baik di dalam data/ maupun di proyek_padi/) ---
here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
OUT.mkdir(exist_ok=True)

# --- 1. kumpulkan foto per kelas ---
foto = {}
for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() == ".jpg")
    if files:
        foto[folder.name] = files

print("=== Jumlah foto per kelas ===")
for k, v in foto.items():
    print(f"{k}: {len(v)} foto")

# --- 2. cek resolusi ---
ukuran = {}
for k, files in foto.items():
    ukuran[k] = []
    for f in files:
        with Image.open(f) as im:
            ukuran[k].append(im.size)          # (lebar, tinggi)

print("\n=== Resolusi (piksel) ===")
for k, s in ukuran.items():
    lebar = [a for a, b in s]
    tinggi = [b for a, b in s]
    print(f"{k}: lebar {min(lebar)}-{max(lebar)}, tinggi {min(tinggi)}-{max(tinggi)}")

# --- 3. cek duplikat (isi berkas persis sama) ---
terlihat, duplikat = {}, []
for k, files in foto.items():
    for f in files:
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h in terlihat:
            duplikat.append((terlihat[h], f))
        else:
            terlihat[h] = f

print(f"\n=== Duplikat: {len(duplikat)} pasang ===")
for a, b in duplikat:
    print(f"- {a.parent.name}/{a.name}  =  {b.parent.name}/{b.name}")

# --- 4. grafik 1: jumlah foto per kelas ---
plt.figure(figsize=(6, 4))
plt.bar(list(foto.keys()), [len(v) for v in foto.values()], color="#4c9f70")
plt.ylabel("Jumlah foto")
plt.title("Jumlah foto per penyakit")
plt.tight_layout()
plt.savefig(OUT / "grafik1_jumlah_per_kelas.png", dpi=150)
plt.close()

# --- 5. grafik 2: contoh foto (4 acak per kelas) ---
random.seed(42)
fig, axes = plt.subplots(len(foto), 4, figsize=(12, 3 * len(foto)))
for i, (k, files) in enumerate(foto.items()):
    for j, f in enumerate(random.sample(files, 4)):
        with Image.open(f) as im:
            axes[i][j].imshow(im)
        axes[i][j].set_title(k, fontsize=9)
        axes[i][j].axis("off")
plt.tight_layout()
plt.savefig(OUT / "grafik2_contoh_foto.png", dpi=150)
plt.close()

# --- 6. grafik 3: sebaran resolusi ---
plt.figure(figsize=(6, 4))
for k, s in ukuran.items():
    plt.scatter([a for a, b in s], [b for a, b in s], label=k, alpha=0.7)
plt.xlabel("Lebar (piksel)")
plt.ylabel("Tinggi (piksel)")
plt.title("Resolusi foto per penyakit")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "grafik3_resolusi.png", dpi=150)
plt.close()

print(f"\nGrafik tersimpan di: {OUT}")