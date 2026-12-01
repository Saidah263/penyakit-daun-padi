"""Hari 7 - evaluasi kritis: ketidakpastian, confusion matrix, galeri salah, ablation, uji permutasi label."""
from pathlib import Path
from collections import Counter
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

warnings.filterwarnings("ignore")
here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"
df = pd.read_csv(OUT / "fitur.csv")

FITUR = {"persen_lesi": "Luas bercak", "jumlah_bercak": "Jumlah bercak", "ukuran_bercak": "Ukuran bercak",
         "elongasi": "Elongasi", "S_bercak": "Saturasi bercak", "V_bercak": "Kecerahan bercak", "exg_daun": "ExG daun"}
kelas = list(df["kelas"].unique())
df["nomor"] = pd.to_numeric(df["berkas"].str.extract(r"(\d+)")[0])
df["grup"] = df["kelas"].str[:3] + "_" + (df["nomor"] // 10).astype(int).astype(str)
for kol in ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi"]:
    df[kol] = np.log1p(df[kol])
kol7 = list(FITUR)
standar = df[df["ukuran_standar"]].reset_index(drop=True)

def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=0, n_jobs=-1)
def aturan():
    return DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0)

def prediksi(buat, kolom, data, n_ulang=10):
    """Prediksi out-of-fold untuk tiap ulangan CV; bentuk (n_ulang, jumlah foto)."""
    X, y, g = data[kolom].to_numpy(), data["kelas"].to_numpy(), data["grup"].to_numpy()
    semua = []
    for seed in range(n_ulang):
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            pred[te] = buat().fit(X[tr], y[tr]).predict(X[te])
        semua.append(pred)
    return np.array(semua)

def bacc_rata(P, y):
    return np.mean([balanced_accuracy_score(y, p) for p in P])

t0 = time.time()
# ---------- 1. Ketidakpastian sebenarnya: bootstrap antar KELOMPOK foto ----------
def bootstrap_grup(data, model_pred, B=2000):
    y, g = data["kelas"].to_numpy(), data["grup"].to_numpy()
    ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}
    rng = np.random.default_rng(0)
    hasil = {n: [] for n in model_pred}
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.choice(ug, len(ug), replace=True)])
        for n, p in model_pred.items():
            hasil[n].append(balanced_accuracy_score(y[ii], p[ii]))
    return {n: np.array(v) * 100 for n, v in hasil.items()}

print("=== 1. Interval kepercayaan 95% (bootstrap antar kelompok foto; akurasi seimbang, %) ===")
for label, data in [("semua 120 foto", df), ("85 foto standar", standar)]:
    p = {"Aturan 2 ambang": prediksi(aturan, ["V_bercak", "elongasi"], data, 1)[0],
         "Logistic Regression": prediksi(lr, kol7, data, 1)[0],
         "Random Forest": prediksi(rf, kol7, data, 1)[0]}
    boot = bootstrap_grup(data, p)
    print(f"\n[{label}]")
    for n, v in boot.items():
        print(f"  {n:<22} {np.median(v):5.1f}   (95%: {np.percentile(v, 2.5):.1f} - {np.percentile(v, 97.5):.1f})")
    for a, b in [("Logistic Regression", "Aturan 2 ambang"), ("Logistic Regression", "Random Forest")]:
        d = boot[a] - boot[b]
        print(f"  selisih {a} - {b}: {np.median(d):+.1f} poin (95%: {np.percentile(d, 2.5):+.1f} sampai {np.percentile(d, 97.5):+.1f})")

# ---------- 2. Confusion matrix (Logistic Regression) ----------
P120 = prediksi(lr, kol7, df)
P85 = prediksi(lr, kol7, standar)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for a, (judul, data, P) in zip(ax, [("semua 120 foto", df, P120), ("85 foto standar", standar, P85)]):
    cm = sum(confusion_matrix(data["kelas"], p, labels=kelas) for p in P).astype(float)
    cm = 100 * cm / cm.sum(axis=1, keepdims=True)
    a.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    a.set_xticks(range(3)); a.set_xticklabels([k.replace(" ", "\n", 1) for k in kelas], fontsize=8)
    a.set_yticks(range(3)); a.set_yticklabels([k.replace(" ", "\n", 1) for k in kelas], fontsize=8)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{cm[i, j]:.0f}%", ha="center", va="center", color="white" if cm[i, j] > 50 else "black")
    a.set_xlabel("Prediksi"); a.set_ylabel("Sebenarnya"); a.set_title(f"Logistic Regression - {judul}")
    print(f"\nConfusion matrix {judul} (% per baris, rata-rata 10 ulangan):")
    print(pd.DataFrame(cm, index=kelas, columns=kelas).round(0).to_string())
plt.tight_layout(); plt.savefig(OUT / "hari7_confusion.png", dpi=130); plt.close()

y = df["kelas"].to_numpy()
benar = (P120 == y)
print("\n=== Akurasi pada foto standar vs foto ukuran lain (model dilatih pada 120 foto) ===")
print(f"  foto 3081x897 (85 foto) : {benar[:, df['ukuran_standar'].to_numpy()].mean()*100:.1f}%")
print(f"  foto ukuran lain (35)   : {benar[:, ~df['ukuran_standar'].to_numpy()].mean()*100:.1f}%")

# ---------- 3. Galeri foto yang paling sering salah ----------
salah = (~benar).sum(axis=0)
urut = np.argsort(-salah)[:8]
peta = {(d.name, f.name): f for d in DATA.iterdir() if d.is_dir() for f in d.rglob("*") if f.suffix.lower() == ".jpg"}
print("\n=== 3. Foto yang paling sering salah diklasifikasikan ===")
fig, axes = plt.subplots(2, 4, figsize=(16, 6))
for ax_, i in zip(axes.ravel(), urut):
    r = df.iloc[i]
    tebakan = Counter(P120[~benar[:, i], i]).most_common(1)
    ax_.axis("off")
    f = peta.get((r.kelas, r.berkas))
    if f is not None:
        with Image.open(f) as im:
            im = im.convert("RGB"); im.thumbnail((700, 350)); ax_.imshow(im)
    ax_.set_title(f"{r.berkas}  ({'standar' if r.ukuran_standar else 'ukuran lain'})\nasli: {r.kelas}\n"
                  f"sering diprediksi: {tebakan[0][0] if tebakan else '-'}  ({salah[i]}/10 ulangan salah)", fontsize=8)
    print(f"  {r.berkas:<14} asli={r.kelas:<22} sering diprediksi={tebakan[0][0] if tebakan else '-':<22} salah {salah[i]}/10")
plt.tight_layout(); plt.savefig(OUT / "hari7_galeri_salah.png", dpi=120); plt.close()

# ---------- 4. Ablation: fitur apa yang benar-benar dibutuhkan? ----------
BENTUK = ["persen_lesi", "jumlah_bercak", "ukuran_bercak", "elongasi"]
WARNA = ["S_bercak", "V_bercak"]
DAUN = ["exg_daun"]
skema = [("Semua 7 fitur", kol7),
         ("Tanpa fitur bentuk/jumlah bercak", WARNA + DAUN),
         ("Tanpa warna bercak", BENTUK + DAUN),
         ("Tanpa ExG daun", BENTUK + WARNA),
         ("Hanya bentuk/jumlah bercak", BENTUK),
         ("Hanya warna bercak", WARNA),
         ("Hanya ExG daun", DAUN)]
print("\n=== 4. Ablation (Logistic Regression, akurasi seimbang %, CV 5-fold x 10) ===")
print(f"{'skema':<36}{'semua 120 foto':>16}{'85 foto standar':>18}")
for nama, kolom in skema:
    a = bacc_rata(prediksi(lr, kolom, df), df["kelas"].to_numpy()) * 100
    b = bacc_rata(prediksi(lr, kolom, standar), standar["kelas"].to_numpy()) * 100
    print(f"{nama:<36}{a:>15.1f}%{b:>17.1f}%")

# ---------- 5. Uji permutasi label ----------
X, g = df[kol7].to_numpy(), df["grup"].to_numpy()
def satu_cv(label):
    pred = np.empty(len(label), dtype=object)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, label, g):
        pred[te] = lr().fit(X[tr], label[tr]).predict(X[te])
    return balanced_accuracy_score(label, pred)
asli = satu_cv(y)
rng = np.random.default_rng(0)
nol = np.array([satu_cv(rng.permutation(y)) for _ in range(200)])
p_nilai = (1 + (nol >= asli).sum()) / (len(nol) + 1)
print("\n=== 5. Uji permutasi label (200 pengacakan) ===")
print(f"akurasi seimbang asli = {asli*100:.1f}%; dengan label diacak: rata-rata {nol.mean()*100:.1f}%, "
      f"maksimum {nol.max()*100:.1f}%; p = {p_nilai:.4f}")
plt.figure(figsize=(6.5, 4))
plt.hist(nol * 100, bins=20, color="gray", alpha=0.8, label="label diacak")
plt.axvline(asli * 100, color="red", label=f"model asli ({asli*100:.0f}%)")
plt.xlabel("Akurasi seimbang (%)"); plt.ylabel("Jumlah pengacakan"); plt.legend()
plt.title("Uji permutasi label (Logistic Regression)")
plt.tight_layout(); plt.savefig(OUT / "hari7_permutasi.png", dpi=130); plt.close()
print(f"\nSelesai dalam {time.time()-t0:.0f} detik. Gambar tersimpan di {OUT}")