"""Hari 5 - PCA dan aturan sederhana sebagai pembanding (baseline), lengkap dengan kontrol jalan pintas."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score

warnings.filterwarnings("ignore")
here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
df = pd.read_csv(OUT / "fitur.csv")

FITUR = {"persen_lesi": "Luas bercak", "jumlah_bercak": "Jumlah bercak", "ukuran_bercak": "Ukuran bercak",
         "elongasi": "Elongasi", "S_bercak": "Saturasi bercak", "V_bercak": "Kecerahan bercak", "exg_daun": "ExG daun"}
kelas = list(df["kelas"].unique())

# foto bernomor berdekatan dianggap satu kelompok (kemungkinan daun/sesi yang sama)
df["nomor"] = pd.to_numeric(df["berkas"].str.extract(r"(\d+)")[0])
df["grup"] = df["kelas"].str[:3] + "_" + (df["nomor"] // 10).astype(int).astype(str)

# ---------- 1. PCA ----------
X = df[list(FITUR)].copy()
for kol in ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi"]:
    X[kol] = np.log1p(X[kol])                       # log agar nilai ekstrem tidak mendominasi
Z = StandardScaler().fit_transform(X)
pca = PCA().fit(Z)
skor = pca.transform(Z)
var = pca.explained_variance_ratio_
print("=== 1. PCA: persen variansi per komponen ===")
print("  ".join(f"PC{i+1}: {v*100:.1f}%" for i, v in enumerate(var)))
print(f"PC1+PC2 = {var[:2].sum()*100:.1f}%\n")
beban = pd.DataFrame(pca.components_[:3].T, index=list(FITUR.values()), columns=["PC1", "PC2", "PC3"])
print("Beban fitur (loading):")
print(beban.round(2).to_string(), "\n")

warna = dict(zip(kelas, ["#1f77b4", "#ff7f0e", "#2ca02c"]))
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].bar(range(1, len(var) + 1), var * 100)
ax[0].plot(range(1, len(var) + 1), np.cumsum(var) * 100, "ko-")
ax[0].set_xlabel("Komponen"); ax[0].set_ylabel("Variansi dijelaskan (%)"); ax[0].set_title("Scree plot")
for k in kelas:
    for standar, tanda in [(True, "o"), (False, "^")]:
        m = (df["kelas"] == k) & (df["ukuran_standar"] == standar)
        ax[1].scatter(skor[m, 0], skor[m, 1], c=warna[k], marker=tanda, alpha=0.7,
                      label=f"{k} ({'3081x897' if standar else 'ukuran lain'})")
ax[1].set_xlabel(f"PC1 ({var[0]*100:.0f}%)"); ax[1].set_ylabel(f"PC2 ({var[1]*100:.0f}%)")
ax[1].set_title("PCA: warna = penyakit, bentuk = ukuran foto"); ax[1].legend(fontsize=7)
im = ax[2].imshow(beban, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(beban.columns)
ax[2].set_yticks(range(len(beban))); ax[2].set_yticklabels(beban.index, fontsize=8)
for i in range(len(beban)):
    for j in range(3):
        ax[2].text(j, i, f"{beban.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax[2].set_title("Beban fitur pada PC1-PC3"); fig.colorbar(im, ax=ax[2])
plt.tight_layout(); plt.savefig(OUT / "hari5_pca.png", dpi=130); plt.close()

# ---------- 2. Aturan sederhana sebagai pembanding ----------
def evaluasi(buat_model, kolom, data, n_ulang=10):
    """Validasi silang 5-fold berulang; foto sekelompok tidak dipisah antara latih dan uji."""
    Xd, y, g = data[kolom].to_numpy(), data["kelas"].to_numpy(), data["grup"].to_numpy()
    acc, bacc = [], []
    for seed in range(n_ulang):
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=object)
        for tr, te in skf.split(Xd, y, g):
            pred[te] = buat_model().fit(Xd[tr], y[tr]).predict(Xd[te])
        acc.append(accuracy_score(y, pred)); bacc.append(balanced_accuracy_score(y, pred))
    return np.mean(acc), np.std(acc), np.mean(bacc)

standar = df[df["ukuran_standar"]]
percobaan = [
    ("Tebakan kelas terbanyak (semua foto)", lambda: DummyClassifier(strategy="most_frequent"), ["persen_lesi"], df),
    ("KONTROL: hanya ukuran foto (semua foto)", lambda: DecisionTreeClassifier(max_depth=3, random_state=0),
     ["lebar_asli", "tinggi_asli"], df),
    ("Aturan 2 ambang: kecerahan + elongasi (semua foto)",
     lambda: DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0),
     ["V_bercak", "elongasi"], df),
    ("Aturan 2 ambang: kecerahan + elongasi (85 foto standar)",
     lambda: DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0),
     ["V_bercak", "elongasi"], standar),
]
print("=== 2. Pembanding sederhana (CV 5-fold x 10 ulang, foto sekelompok tidak dipisah) ===")
print(f"{'model':<58}{'akurasi':>16}{'akurasi seimbang':>18}")
for nama, buat, kolom, data in percobaan:
    a, s, b = evaluasi(buat, kolom, data)
    print(f"{nama:<58}{a*100:>9.1f}% ± {s*100:.1f}{b*100:>14.1f}%")

# ---------- 3. Aturan yang dipelajari (agar bisa dibaca manusia) ----------
pohon = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0).fit(
    df[["V_bercak", "elongasi"]], df["kelas"])
print("\n=== 3. Aturan 2 ambang yang dipelajari dari seluruh data (untuk dibaca, bukan untuk dievaluasi) ===")
print(export_text(pohon, feature_names=["V_bercak", "elongasi"]))
print(f"Tersimpan: {OUT / 'hari5_pca.png'}")