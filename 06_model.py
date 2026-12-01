"""Hari 6 - Logistic Regression dan Random Forest, dibandingkan dengan aturan sederhana dan kontrol."""
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, accuracy_score, recall_score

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
    df[kol] = np.log1p(df[kol])                      # log agar nilai ekstrem tidak mendominasi
kol7 = list(FITUR)
standar = df[df["ukuran_standar"]].reset_index(drop=True)

def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=0, n_jobs=-1)
def aturan():
    return DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0)
def kontrol():
    return DecisionTreeClassifier(max_depth=3, random_state=0)

def evaluasi(buat, kolom, data, n_ulang=10):
    """CV 5-fold berulang; foto sekelompok tidak dipisah. Mengembalikan skor per ulangan dan recall per kelas."""
    X, y, g = data[kolom].to_numpy(), data["kelas"].to_numpy(), data["grup"].to_numpy()
    acc, bacc, rec = [], [], []
    for seed in range(n_ulang):
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            pred[te] = buat().fit(X[tr], y[tr]).predict(X[te])
        acc.append(accuracy_score(y, pred)); bacc.append(balanced_accuracy_score(y, pred))
        rec.append(recall_score(y, pred, labels=kelas, average=None))
    return np.array(acc), np.array(bacc), np.mean(rec, axis=0)

# ---------- 1. Perbandingan model ----------
daftar = [("Aturan 2 ambang", aturan, ["V_bercak", "elongasi"]),
          ("Logistic Regression", lr, kol7),
          ("Random Forest", rf, kol7)]
hasil, baris = {}, []
t0 = time.time()
for nama, buat, kolom in daftar:
    for label, data in [("semua 120 foto", df), ("85 foto standar", standar)]:
        a, b, r = evaluasi(buat, kolom, data)
        hasil[(nama, label)] = b
        baris.append({"model": nama, "data": label, "akurasi": a.mean() * 100, "sd": a.std() * 100,
                      "akurasi_seimbang": b.mean() * 100,
                      **{f"recall_{k}": v * 100 for k, v in zip(kelas, r)}})
a, b, r = evaluasi(kontrol, ["lebar_asli", "tinggi_asli"], df)
hasil[("KONTROL: hanya ukuran foto", "semua 120 foto")] = b
baris.append({"model": "KONTROL: hanya ukuran foto", "data": "semua 120 foto", "akurasi": a.mean() * 100,
              "sd": a.std() * 100, "akurasi_seimbang": b.mean() * 100,
              **{f"recall_{k}": v * 100 for k, v in zip(kelas, r)}})
tabel = pd.DataFrame(baris)
tabel.to_csv(OUT / "hari6_hasil.csv", index=False)
print("=== 1. Perbandingan model (CV 5-fold x 10 ulang, foto sekelompok tidak dipisah) ===")
print(tabel.round(1).to_string(index=False))
sel = hasil[("Random Forest", "semua 120 foto")] - hasil[("Logistic Regression", "semua 120 foto")]
print(f"\nSelisih akurasi seimbang Random Forest - Logistic Regression (120 foto): "
      f"{sel.mean()*100:+.1f} poin ± {sel.std()*100:.1f} (antar 10 ulangan)")
sel2 = hasil[("Logistic Regression", "semua 120 foto")] - hasil[("Aturan 2 ambang", "semua 120 foto")]
print(f"Selisih Logistic Regression - Aturan 2 ambang (120 foto): {sel2.mean()*100:+.1f} poin ± {sel2.std()*100:.1f}")

fig, ax = plt.subplots(figsize=(9, 5))
nama_model = ["KONTROL: hanya ukuran foto", "Aturan 2 ambang", "Logistic Regression", "Random Forest"]
for i, (label, warna) in enumerate([("semua 120 foto", "#4c72b0"), ("85 foto standar", "#dd8452")]):
    xs, ms, ss = [], [], []
    for j, m in enumerate(nama_model):
        if (m, label) in hasil:
            xs.append(j + (i - 0.5) * 0.35); ms.append(hasil[(m, label)].mean() * 100); ss.append(hasil[(m, label)].std() * 100)
    ax.bar(xs, ms, 0.33, yerr=ss, capsize=4, label=label, color=warna)
ax.axhline(100 / 3, color="k", ls="--", lw=1, label="tebakan acak (33%)")
ax.set_xticks(range(len(nama_model))); ax.set_xticklabels([m.replace(": ", ":\n") for m in nama_model], fontsize=8)
ax.set_ylabel("Akurasi seimbang (%)"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
ax.set_title("Perbandingan model (rata-rata ± SD antar 10 ulangan CV)")
plt.tight_layout(); plt.savefig(OUT / "hari6_perbandingan.png", dpi=130); plt.close()

# ---------- 2. Fitur penting (Random Forest, permutation importance pada data uji) ----------
X, y, g = df[kol7].to_numpy(), df["kelas"].to_numpy(), df["grup"].to_numpy()
imp = []
for seed in range(3):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        m = rf().fit(X[tr], y[tr])
        p = permutation_importance(m, X[te], y[te], scoring="balanced_accuracy", n_repeats=10, random_state=seed)
        imp.append(p.importances_mean)
imp = np.array(imp)
urut = np.argsort(imp.mean(axis=0))
print("\n=== 2. Fitur penting: penurunan akurasi seimbang bila fitur diacak (data uji) ===")
for i in urut[::-1]:
    print(f"  {FITUR[kol7[i]]:<18} {imp.mean(axis=0)[i]*100:5.1f} poin ± {imp.std(axis=0)[i]*100:.1f}")
plt.figure(figsize=(7, 4))
plt.barh([FITUR[kol7[i]] for i in urut], imp.mean(axis=0)[urut] * 100, xerr=imp.std(axis=0)[urut] * 100, capsize=3)
plt.xlabel("Penurunan akurasi seimbang (poin %)"); plt.title("Fitur penting (Random Forest)")
plt.tight_layout(); plt.savefig(OUT / "hari6_fitur_penting.png", dpi=130); plt.close()

# ---------- 3. Koefisien Logistic Regression (untuk dibaca) ----------
model_lr = lr().fit(df[kol7], df["kelas"])
koef = pd.DataFrame(model_lr[-1].coef_.T, index=list(FITUR.values()), columns=model_lr[-1].classes_)
print("\n=== 3. Koefisien Logistic Regression (fitur dibakukan; positif = menaikkan peluang penyakit itu) ===")
print(koef.round(2).to_string())

# ---------- 4. Kurva belajar ----------
fraksi = [0.3, 0.5, 0.7, 0.85, 1.0]
plt.figure(figsize=(7, 4.5))
for nama, buat in [("Logistic Regression", lr), ("Random Forest", rf)]:
    skor = {f: [] for f in fraksi}; n_latih = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            n_latih.append(len(tr))
            for f in fraksi:
                pilih = np.concatenate([rng.choice(tr[y[tr] == c], max(2, int(round(f * (y[tr] == c).sum()))), replace=False)
                                        for c in kelas])
                pred = buat().fit(X[pilih], y[pilih]).predict(X[te])
                skor[f].append(balanced_accuracy_score(y[te], pred))
    xs = [f * np.mean(n_latih) for f in fraksi]
    m = np.array([np.mean(skor[f]) for f in fraksi]) * 100
    s = np.array([np.std(skor[f]) for f in fraksi]) * 100
    plt.plot(xs, m, "o-", label=nama); plt.fill_between(xs, m - s, m + s, alpha=0.2)
    print(f"\nKurva belajar {nama}: " + ", ".join(f"{x:.0f} foto → {v:.1f}%" for x, v in zip(xs, m)))
plt.axhline(100 / 3, color="k", ls="--", lw=1)
plt.xlabel("Jumlah foto latih"); plt.ylabel("Akurasi seimbang pada data uji (%)")
plt.title("Kurva belajar (rata-rata ± SD)"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "hari6_kurva_belajar.png", dpi=130); plt.close()
print(f"\nSelesai dalam {time.time()-t0:.0f} detik. Gambar dan tabel tersimpan di {OUT}")