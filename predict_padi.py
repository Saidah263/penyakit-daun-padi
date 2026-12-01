"""Prediksi penyakit daun padi dari foto.
Pemakaian:  python predict_padi.py "C:/jalan/foto1.jpg" "C:/jalan/foto2.jpg"
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from padi_lib import ekstrak_fitur, FITUR, LOG

warnings.filterwarnings("ignore")
here = Path(__file__).parent
DATA = here if here.name == "data" else here / "data"
OUT = DATA.parent / "hasil"

def latih():
    """Melatih Logistic Regression pada seluruh 120 foto (fitur.csv)."""
    df = pd.read_csv(OUT / "fitur.csv")
    X = df[FITUR].copy()
    for k in LOG:
        X[k] = np.log1p(X[k])
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)).fit(X, df["kelas"])

def prediksi(model, foto):
    f = ekstrak_fitur(foto)
    if f["persen_daun"] < 5:
        return {"hasil": "daun tidak terdeteksi (periksa foto: latar/daun)"}
    if np.isnan(f["V_bercak"]):
        return {"hasil": "tidak ada bercak terdeteksi (model tidak dilatih untuk daun sehat)"}
    x = pd.DataFrame([{k: f[k] for k in FITUR}])
    for k in LOG:
        x[k] = np.log1p(x[k])
    p = model.predict_proba(x)[0]
    return {"hasil": model.classes_[int(np.argmax(p))], "peluang": dict(zip(model.classes_, np.round(p * 100, 1)))}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Pemakaian: python predict_padi.py "C:/jalan/foto.jpg" ...')
    model = latih()
    for foto in sys.argv[1:]:
        r = prediksi(model, foto)
        print(f"\n{Path(foto).name}: {r['hasil']}")
        for k, v in r.get("peluang", {}).items():
            print(f"    {k:<24} {v:5.1f}%")
    print("\nCatatan: model dilatih pada 120 foto daun tunggal (latar terang/gelap) untuk 3 penyakit; "
          "akurasi perkiraan sekitar 76% (rentang 95%: kira-kira 67-85%). "
          "Bukan alat diagnosis; tidak berlaku untuk foto lapangan atau penyakit lain.")