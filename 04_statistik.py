"""Hari 4 - uji statistik sederhana, grafik ketidakpastian, korelasi, dan pemeriksaan jalan pintas."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
df = pd.read_csv(OUT / "fitur.csv")

FITUR = {"persen_lesi": "Luas bercak (% daun)", "jumlah_bercak": "Jumlah bercak",
         "ukuran_bercak": "Ukuran bercak (% daun)", "elongasi": "Elongasi bercak",
         "S_bercak": "Saturasi bercak", "V_bercak": "Kecerahan bercak", "exg_daun": "ExG daun sehat"}
kelas = list(df["kelas"].unique())
rng = np.random.default_rng(0)

# ---------- 1. Uji Kruskal-Wallis (3 penyakit) + ukuran efek ----------
baris = []
for kol, nama in FITUR.items():
    grup = [df.loc[df["kelas"] == k, kol].dropna() for k in kelas]
    n, k = sum(len(g) for g in grup), len(grup)
    try:
        H, p = stats.kruskal(*grup)
    except ValueError:                      # semua nilai identik
        H, p = np.nan, np.nan
    eta2 = max(0.0, (H - k + 1) / (n - k)) if n > k else np.nan
    baris.append({"fitur": nama, "n": n, "H": H, "p": p, "eta2_H": eta2})
uji = pd.DataFrame(baris)
uji["efek"] = pd.cut(uji["eta2_H"], [-1, 0.01, 0.06, 0.14, 10],
                     labels=["sangat kecil", "kecil", "sedang", "besar"])
uji.to_csv(OUT / "hari4_uji.csv", index=False)
print("=== 1. Apakah ketiga penyakit berbeda pada fitur ini? (Kruskal-Wallis) ===")
print(uji.round(4).to_string(index=False))
print("(efek: eta2_H >= 0,14 besar; 0,06-0,14 sedang; 0,01-0,06 kecil)\n")

# ---------- 2. Median + interval kepercayaan 95% (bootstrap) ----------
def ci_median(x, B=2000):
    x = x.dropna().to_numpy()
    meds = np.median(rng.choice(x, (B, len(x)), replace=True), axis=1)
    return np.median(x), *np.percentile(meds, [2.5, 97.5])

fig, axes = plt.subplots(2, 4, figsize=(15, 7))
for ax, (kol, nama) in zip(axes.ravel(), FITUR.items()):
    for i, k in enumerate(kelas):
        m, lo, hi = ci_median(df.loc[df["kelas"] == k, kol])
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", capsize=5)
    ax.set_xticks(range(len(kelas)))
    ax.set_xticklabels([k.replace(" ", "\n", 1) for k in kelas], fontsize=7)
    ax.set_xlim(-0.5, len(kelas) - 0.5)
    ax.set_title(nama, fontsize=9)
for ax in axes.ravel()[len(FITUR):]:
    ax.axis("off")
fig.suptitle("Median per penyakit dan interval kepercayaan 95% (bootstrap)", fontsize=11)
plt.tight_layout()
plt.savefig(OUT / "hari4_median_ci.png", dpi=130)
plt.close()

# ---------- 3. Korelasi antar fitur (Spearman) ----------
korelasi = df[list(FITUR)].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(korelasi, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(FITUR))); ax.set_xticklabels(list(FITUR.values()), rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(FITUR))); ax.set_yticklabels(list(FITUR.values()), fontsize=8)
for i in range(len(FITUR)):
    for j in range(len(FITUR)):
        ax.text(j, i, f"{korelasi.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, label="korelasi Spearman")
ax.set_title("Korelasi antar fitur")
plt.tight_layout()
plt.savefig(OUT / "hari4_korelasi.png", dpi=130)
plt.close()

# ---------- 4. Kontrol jalan pintas: foto ukuran standar vs lain, dalam penyakit yang sama ----------
print("=== 2. Kontrol: apakah fitur berbeda antara foto 3081x897 dan foto berukuran lain? ===")
print("(dalam penyakit yang sama; * = p < 0,01, kemungkinan fitur ikut mencerminkan sumber foto)")
for k in kelas:
    sub = df[df["kelas"] == k]
    a, b = sub[sub["ukuran_standar"]], sub[~sub["ukuran_standar"]]
    if len(a) < 5 or len(b) < 5:
        print(f"\n{k}: tidak bisa dibandingkan ({len(a)} foto standar, {len(b)} foto lain)")
        continue
    print(f"\n{k} ({len(a)} standar vs {len(b)} lain)")
    for kol, nama in FITUR.items():
        x, y = a[kol].dropna(), b[kol].dropna()
        if len(x) < 5 or len(y) < 5:
            continue
        try:
            p = stats.mannwhitneyu(x, y).pvalue
        except ValueError:
            p = np.nan
        print(f"  {nama:<26} median {x.median():8.3f} vs {y.median():8.3f}   p = {p:.3f} {'*' if p < 0.01 else ''}")

# ---------- 5. Kontrol foto "bertetangga": nomor berkas berdekatan ----------
print("\n=== 3. Contoh nama berkas ===")
print(df.groupby("kelas")["berkas"].apply(lambda s: ", ".join(s.head(4))).to_string())
df["nomor"] = pd.to_numeric(df["berkas"].str.extract(r"(\d+)")[0], errors="coerce")
X = df[list(FITUR)]
Z = ((X - X.median()) / (X.std() + 1e-9)).fillna(0)
tetangga, lain = [], []
for k in kelas:
    idx = list(df.index[(df["kelas"] == k) & df["nomor"].notna()])
    for a_i in range(len(idx)):
        for b_i in range(a_i + 1, len(idx)):
            i, j = idx[a_i], idx[b_i]
            d = np.abs(Z.loc[i] - Z.loc[j]).mean()
            (tetangga if abs(df.at[i, "nomor"] - df.at[j, "nomor"]) <= 2 else lain).append(d)
print("\n=== 4. Apakah foto bernomor berdekatan (selisih <= 2) lebih mirip? ===")
print(f"pasangan bertetangga: {len(tetangga)}, jarak fitur rata-rata = {np.mean(tetangga) if tetangga else np.nan:.2f}")
print(f"pasangan lainnya    : {len(lain)}, jarak fitur rata-rata = {np.mean(lain):.2f}")
print("(jika jarak tetangga jauh lebih kecil, foto berdekatan kemungkinan daun yang sama)")

print(f"\nTersimpan di {OUT}: hari4_uji.csv, hari4_median_ci.png, hari4_korelasi.png")