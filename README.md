# Klasifikasi Penyakit Daun Padi dari Fitur Warna, Bentuk, dan Jumlah Bercak

Proyek RBL mata kuliah *Topik Khusus Sains Data Fisika* (FI-4172), ITB.
Penulis: Salma Amirah Fathonah, Saidah Nuraini, Marsha Zhalyka Febrianthy

## Pertanyaan riset

1. Apakah warna, bentuk, dan jumlah bercak pada foto daun padi cukup untuk membedakan tiga penyakit
   (*bacterial leaf blight*, *brown spot*, *leaf smut*)?
2. Pada data yang sangat terbatas (N = 120), apakah machine learning memberi keunggulan yang terbukti
   dibanding aturan ambang sederhana berbasis fisika?

## Data

- **Rice Leaf Diseases**: Shah, J., Prajapati, H., & Dabhi, V. (2017). UCI Machine Learning Repository.
  https://doi.org/10.24432/C5R013 (lisensi CC BY 4.0). Salinan juga ada di Kaggle (`vbookshelf/rice-leaf-diseases`).
- 120 foto jpg, tiga penyakit masing-masing 40 foto.
- Dataset **tidak disertakan** di repositori ini. Unduh sendiri, lalu letakkan satu folder per penyakit
  di dalam folder `data/`.
- **Catatan penting:** foto terdiri atas dua kelompok berbeda. 85 foto berukuran 3081 x 897 piksel
  (semua foto *bacterial leaf blight*) dan 35 foto berukuran lain (*brown spot* DSC_0100-0121 dan
  *leaf smut* DSC_0500-0516). Analisis dilaporkan pada 120 foto dan pada 85 foto standar.

## Metode

1. **Pra-pemrosesan:** semua foto diseragamkan (sisi terpendek 200 px).
2. **Segmentasi daun:** latar = piksel dengan saturasi < 0,15 atau kecerahan < 0,15 (HSV), dibersihkan
   dengan operasi morfologi.
3. **Segmentasi bercak:** piksel daun dengan hue < 50 derajat (cokelat/jerami).
4. **Tujuh fitur** yang tidak bergantung resolusi: luas bercak (% daun), jumlah bercak (per 10.000 px daun),
   ukuran bercak rata-rata, elongasi bercak, saturasi bercak, kecerahan bercak, dan ExG daun sehat.
5. **Statistik:** uji Kruskal-Wallis (ukuran efek eta kuadrat), bootstrap median, korelasi Spearman, PCA.
6. **Model:** aturan 2 ambang (pohon keputusan kedalaman 2 pada kecerahan dan elongasi bercak),
   Logistic Regression, Random Forest.
7. **Validasi:** validasi silang 5-fold berulang 10 kali. Foto bernomor berdekatan dalam satu penyakit
   (blok 10 nomor berkas) tidak dipisahkan antara data latih dan uji. Metrik: akurasi seimbang.
   Interval kepercayaan dengan bootstrap antar kelompok foto.
8. **Kontrol dan uji kritis:** model hanya dari ukuran foto, uji permutasi label (200 pengacakan),
   ablation kelompok fitur, galeri foto yang salah diklasifikasikan.

## Hasil utama

Akurasi seimbang (%), dengan interval kepercayaan 95% (bootstrap antar kelompok foto, `hari7.py`):

| Model | 120 foto | 85 foto standar |
|---|---|---|
| Tebakan acak | 33 | 33 |
| Kontrol: hanya ukuran foto | 39,6 | - |
| Aturan 2 ambang | 76,3 (68,5-83,2) | 67,4 (55,5-81,5) |
| Logistic Regression | 76,4 (67,3-84,7) | 82,1 (71,8-90,7) |
| Random Forest | 69,6 (60,0-80,6) | 75,5 (63,0-87,5) |

Titik tengah di tabel berasal dari satu ulangan validasi silang. Rata-rata 10 ulangan (`hari6.py`):
aturan 2 ambang 76,0 dan 70,8; Logistic Regression 76,1 dan 84,5; Random Forest 69,1 dan 75,0
(120 foto dan 85 foto standar). Simpangan baku antar ulangan (0,4-3,3 poin) hanya mengukur variasi
pembagian data, bukan ketidakpastian akibat jumlah foto yang sedikit.

- Selisih antar model **tidak terbukti**: interval kepercayaan 95% semua selisih mencakup 0. Pada 120 foto,
  Logistic Regression - aturan 2 ambang = +0,3 poin (-12,4 sampai +11,3) dan Logistic Regression - Random Forest
  = +6,4 poin (-0,7 sampai +13,4).
- Bentuk dan jumlah bercak adalah pembeda utama. Kebingungan terbesar ada pada *brown spot* dan *leaf smut*.
- Uji permutasi label: p < 0,01.
- Foto kelompok lain jauh lebih sulit (akurasi sekitar 61% dibanding 83% pada foto standar).

### Analisis ablation (Logistic Regression, akurasi seimbang %, rata-rata 10 ulangan)

| Skema fitur | 120 foto | 85 foto standar |
|---|---|---|
| Semua 7 fitur | 76,1 | 84,5 |
| Tanpa bentuk/jumlah bercak | 65,2 | 72,8 |
| Tanpa warna bercak | 65,8 | 85,4 |
| Tanpa ExG daun | 74,8 | 85,7 |
| Hanya bentuk/jumlah bercak | 64,2 | 85,0 |
| Hanya warna bercak | 58,4 | 65,1 |
| Hanya ExG daun | 36,7 | 62,8 |

- Fitur terpenting menurut Random Forest (penurunan akurasi seimbang bila fitur diacak): elongasi
  11,2 +- 6,1 poin, kecerahan bercak 5,1 +- 6,4, ukuran bercak 4,9 +- 4,5, ExG daun 4,0 +- 5,5. Fitur lain sekitar 0-1 poin.
- Warna bercak membantu pada 120 foto tetapi tidak pada 85 foto standar. ExG daun hampir tidak menambah akurasi
  dan paling rentan terhadap pengaruh sumber foto.
- Confusion matrix (Logistic Regression, 120 foto): *brown spot* tertukar dengan *leaf smut* pada 23% kasus dan
  sebaliknya 26%. Pada 85 foto standar, masing-masing 10% dan 12%.

![Ringkasan](hasil/hari8_ringkasan.png)

## Keterbatasan

- Hanya 120 foto, sehingga interval kepercayaan lebar.
- Dataset terdiri atas dua kelompok foto dengan gaya berbeda, dan sebagian foto tampak berasal dari daun yang sama.
- Latar terang atau gelap dan satu daun per foto. Hasil belum tentu berlaku untuk foto lapangan.
- Tidak ada kelas daun sehat, dan hanya tiga penyakit.
- Segmentasi memakai ambang yang diatur manual. Bintik *leaf smut* yang sangat kecil dan foto buram
  diperbesar kurang andal.
- Pemilihan fitur dan analisis ablation memakai data yang sama dengan evaluasi, jadi dibaca sebagai
  analisis sensitivitas, bukan hasil yang dioptimalkan.

## Cara menjalankan

```
pip install pillow matplotlib scipy pandas scikit-learn
```

Jalankan berurutan (skrip dapat berada di folder `data/` atau di folder proyek):

| Skrip | Fungsi |
|---|---|
| `hari1.py`, `hari1b.py` | Audit data: jumlah, resolusi, duplikat, latar |
| `hari2.py` | Segmentasi daun dan bercak, pemeriksaan visual |
| `hari3.py` | Ekstraksi fitur ke `hasil/fitur.csv` dan boxplot |
| `hari4.py` | Uji statistik, interval, korelasi, kontrol kelompok foto |
| `hari5.py` | PCA dan aturan sederhana |
| `hari6.py` | Perbandingan model, fitur penting, kurva belajar |
| `hari7.py` | Interval kepercayaan, confusion matrix, galeri salah, ablation, uji permutasi |
| `hari8.py` | Gambar ringkasan |

`hari6.py` dan `hari7.py` memerlukan beberapa menit (di satu laptop, `hari6.py` sekitar 7 menit). Peringatan
`UserWarning: sklearn.utils.parallel.delayed ...` yang muncul tidak memengaruhi hasil.

## Memprediksi foto baru

```
python predict_padi.py "C:/jalan/foto.jpg"
```

Keluarannya berupa penyakit yang diprediksi beserta peluang tiap kelas. Model hanya dilatih pada foto daun
tunggal berlatar terang atau gelap untuk tiga penyakit, dan **bukan alat diagnosis**.

## Sitasi data

Shah, J., Prajapati, H., & Dabhi, V. (2017). *Rice Leaf Diseases* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5R013
