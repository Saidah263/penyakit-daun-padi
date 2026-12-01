"""Hari 8 - satu figure ringkasan (4 panel) dari seluruh analisis."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")
here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
mentah = pd.read_csv(OUT / "fitur.csv")
hasil6 = pd.read_csv(OUT / "hari6_hasil.csv")

FITUR = ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi", "S_bercak", "V_bercak", "exg_daun"]
LOG = ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi"]
kelas = list(mentah["kelas"].unique())
warna = dict(zip(kelas, ["#1f77b4", "#ff7f0e", "#2ca02c"]))
df = mentah.copy()
for k in LOG:
    df[k] = np.log1p(df[k])
df["nomor"] = pd.to_numeric(df["berkas"].str.extract(r"(\d+)")[0])
df["grup"] = df["kelas"].str[:3] + "_" + (df["nomor"] // 10).astype(int).astype(str)

fig, ax = plt.subplots(2, 2, figsize=(14, 11))

# (a) PCA
Z = StandardScaler().fit_transform(df[FITUR])
pca = PCA().fit(Z); skor = pca.transform(Z); var = pca.explained_variance_ratio_
for k in kelas:
    for standar, tanda in [(True, "o"), (False, "^")]:
        m = (df["kelas"] == k) & (df["ukuran_standar"] == standar)
        ax[0, 0].scatter(skor[m, 0], skor[m, 1], c=warna[k], marker=tanda, alpha=0.7,
                         label=f"{k} ({'standar' if standar else 'ukuran lain'})")
ax[0, 0].set_xlabel(f"PC1 ({var[0]*100:.0f}%): pucat-memanjang  ←→  jenuh-gelap-bulat")
ax[0, 0].set_ylabel(f"PC2 ({var[1]*100:.0f}%): sedikit & besar  ←→  banyak & kecil")
ax[0, 0].set_title("(a) PCA 7 fitur"); ax[0, 0].legend(fontsize=7)

# (b) ruang aturan 2 ambang (fitur mentah)
pohon = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0).fit(
    mentah[["V_bercak", "elongasi"]], mentah["kelas"])
for k in kelas:
    m = mentah["kelas"] == k
    ax[0, 1].scatter(mentah.loc[m, "V_bercak"], mentah.loc[m, "elongasi"], c=warna[k], alpha=0.7, label=k)
ax[0, 1].set_yscale("log")
t = pohon.tree_
if t.node_count == 7 and t.feature[0] == 0 and t.feature[1] == 1 and t.feature[4] == 1:
    x0, x1 = mentah["V_bercak"].min(), mentah["V_bercak"].max()
    ax[0, 1].axvline(t.threshold[0], color="k", ls="--", lw=1)
    ax[0, 1].hlines(t.threshold[1], x0, t.threshold[0], color="k", ls="--", lw=1)
    ax[0, 1].hlines(t.threshold[4], t.threshold[0], x1, color="k", ls="--", lw=1)
ax[0, 1].set_xlabel("Kecerahan bercak (V)"); ax[0, 1].set_ylabel("Elongasi bercak (log)")
ax[0, 1].set_title("(b) Aturan 2 ambang (garis putus-putus)"); ax[0, 1].legend(fontsize=8)

# (c) perbandingan model (dari hari6_hasil.csv)
urut = ["KONTROL: hanya ukuran foto", "Aturan 2 ambang", "Logistic Regression", "Random Forest"]
for i, (label, w) in enumerate([("semua 120 foto", "#4c72b0"), ("85 foto standar", "#dd8452")]):
    s = hasil6[hasil6["data"] == label].set_index("model")
    xs = [urut.index(m) + (i - 0.5) * 0.35 for m in s.index]
    ax[1, 0].bar(xs, s["akurasi_seimbang"], 0.33, label=label, color=w)
ax[1, 0].axhline(100 / 3, color="k", ls="--", lw=1, label="tebakan acak")
ax[1, 0].set_xticks(range(4)); ax[1, 0].set_xticklabels([m.replace(": ", ":\n") for m in urut], fontsize=8)
ax[1, 0].set_ylim(0, 100); ax[1, 0].set_ylabel("Akurasi seimbang (%)"); ax[1, 0].legend(fontsize=8)
ax[1, 0].set_title("(c) Perbandingan model (CV berkelompok, 10 ulangan)")

# (d) confusion matrix Logistic Regression, 120 foto
X, y, g = df[FITUR].to_numpy(), df["kelas"].to_numpy(), df["grup"].to_numpy()
cm = np.zeros((3, 3))
for seed in range(10):
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    cm += confusion_matrix(y, pred, labels=kelas)
cm = 100 * cm / cm.sum(axis=1, keepdims=True)
ax[1, 1].imshow(cm, cmap="Blues", vmin=0, vmax=100)
ax[1, 1].set_xticks(range(3)); ax[1, 1].set_xticklabels([k.replace(" ", "\n", 1) for k in kelas], fontsize=8)
ax[1, 1].set_yticks(range(3)); ax[1, 1].set_yticklabels([k.replace(" ", "\n", 1) for k in kelas], fontsize=8)
for i in range(3):
    for j in range(3):
        ax[1, 1].text(j, i, f"{cm[i, j]:.0f}%", ha="center", va="center", color="white" if cm[i, j] > 50 else "black")
ax[1, 1].set_xlabel("Prediksi"); ax[1, 1].set_ylabel("Sebenarnya")
ax[1, 1].set_title("(d) Logistic Regression: confusion matrix (120 foto)")

fig.suptitle("Klasifikasi penyakit daun padi dari fitur warna, bentuk, dan jumlah bercak (120 foto)", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "hari8_ringkasan.png", dpi=140)
plt.close()
print(f"Tersimpan: {OUT / 'hari8_ringkasan.png'}")