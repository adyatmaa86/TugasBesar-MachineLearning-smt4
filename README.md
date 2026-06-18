# 🏥 Klasifikasi Penyakit Jantung (Gaussian Naive Bayes)

Proyek ini adalah aplikasi interaktif berbasis CLI untuk memprediksi potensi penyakit jantung pada pasien dengan algoritma **Gaussian Naive Bayes** dan perbandingan model lainnya. Dilengkapi preprocessing data lengkap, deteksi & penanganan outlier, SMOTE untuk data tidak seimbang, pemisahan fitur-target, evaluasi performa (Train-Test Split 80:20), Stratified K-Fold Cross Validation, ROC-AUC, seleksi fitur, GridSearchCV, dan perbandingan dataset.

---

## 🛠️ Persyaratan & Instalasi

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

Pastikan file dataset `heart.csv` (dan/atau `heart1.csv`) berada di direktori yang sama.

---

## 🖥️ Alur Program & Penjelasan Menu Interaktif

Program utama (`main.py`) dirancang secara interaktif dengan menu bernomor `0` sampai `22`.

### 📊 Tahap 1: Pemahaman & Eksplorasi Data
* **`[1] Load/Pilih Dataset`** — Membaca file `.csv` secara dinamis, lihat 5 baris pertama, atau pilih dataset lain di direktori.
* **`[2] Cek Missing Value`** — Memeriksa nilai kosong (NaN/Null) di setiap kolom.
* **`[3] Cek Duplikasi`** — Menghitung & menampilkan indeks data duplikat.
* **`[4] Preprocessing (Hapus Duplikat)`** — Membersihkan dataset dari baris duplikat.
* **`[5] Deteksi & Penanganan Outlier`** — Mendeteksi outlier dengan metode IQR dan menawarkan opsi capping (IQR) untuk menanganinya.
* **`[6] Cek Ketidakseimbangan Kelas & SMOTE`** — Mengecek rasio kelas target; jika tidak seimbang (< 0.8), dapat menerapkan SMOTE untuk resample data training.
* **`[7] Heatmap Korelasi`** — Menampilkan & menyimpan heatmap korelasi antarfitur.
* **`[8] Visualisasi EDA`** — Menampilkan distribusi fitur per kelas (histogram), boxplot fitur vs target, pairplot, atau semua EDA lengkap.

### ⚙️ Tahap 2: Pembagian & Transformasi Data
* **`[9] Pisah X dan y`** — Memisahkan fitur (13 indikator) dan target (output).
* **`[10] StandardScaler`** — Standarisasi fitur (mean=0, std=1).
* **`[11] Train-Test Split 80:20`** — Membagi data menjadi 80% train dan 20% test (stratified).

### 🧠 Tahap 3: Model Naive Bayes & Evaluasi
* **`[12] Inisialisasi & Pelatihan Model (GNB)`** — Mempersiapkan & melatih model Gaussian Naive Bayes.
* **`[13] Prediksi pada Data Uji`** — Menampilkan 10 hasil prediksi vs aktual.
* **`[14] Evaluasi Lengkap (Semua Metrik + CM)`** — Menampilkan accuracy, precision, recall, F1-score, classification report, dan confusion matrix dengan visualisasi.
* **`[15] Kurva ROC-AUC`** — Menghitung AUC dan menampilkan kurva ROC.
* **`[16] Importansi Fitur & Seleksi Fitur`** — Menampilkan feature importance (Random Forest), serta opsi SelectKBest, RFE, atau perbandingan performa SelectKBest (5 fitur) vs semua fitur.

### 🧪 Tahap 4: Pengujian Kasus Baru & Validasi Lanjut
* **`[17] Prediksi Pasien Baru (Interaktif)`** — Simulasi prediksi dengan data contoh atau input manual interaktif (13 parameter medis) dengan probabilitas prediksi.
* **`[18] Stratified K-Fold Cross Validation`** — Validasi silang 5 lipatan dengan performa per-fold dan rata-rata.
* **`[19] Visualisasi Confusion Matrix K-Fold`** — Menampilkan & menyimpan akumulasi CM dari seluruh fold.
* **`[20] Benchmark 5 Model + Penyetelan Parameter`** — Membandingkan GNB, Logistic Regression, Decision Tree, Random Forest, dan KNN (default & ROC-AUC). Juga mendukung GridSearchCV untuk tuning hyperparameter secara individu atau semua model.
* **`[21] Perbandingan Dataset (heart vs heart1)`** — Membandingkan performa GNB pada dua dataset, termasuk benchmark semua model di `heart1.csv`.
* **`[22] Simpan Model & Scaler`** — Mengekspor model GNB dan StandardScaler ke folder `models/` (.pkl).

---

## 🚀 Cara Menjalankan

```bash
python main.py
```

Gunakan tombol angka **0-22** sesuai panduan menu interaktif untuk mengeksplorasi setiap tahapan machine learning.
