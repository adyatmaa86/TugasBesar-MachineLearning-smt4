# 🏥 Klasifikasi Penyakit Jantung (Gaussian Naive Bayes)

Proyek ini adalah aplikasi interaktif berbasis Command Line Interface (CLI) untuk memprediksi potensi penyakit jantung pada pasien dengan algoritma **Gaussian Naive Bayes**. Dilengkapi dengan preprocessing data yang lengkap, pemisahan fitur-target, evaluasi performa model menggunakan *Train-Test Split (80:20)*, dan teknik evaluasi tingkat lanjut *Stratified K-Fold Cross Validation*.

---

## 🛠️ Persyaratan & Instalasi

Sebelum menjalankan program, pastikan Anda telah menginstal pustaka Python yang diperlukan:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Pastikan file dataset `heart.csv` berada di direktori yang sama dengan file program `bagusganteng.py`.

---

## 🖥️ Alur Program & Penjelasan Menu Interaktif

Program ini dirancang secara interaktif dengan menu navigasi bernomor `0` sampai `22`. Berikut adalah penjelasan detil untuk setiap menu:

### 📊 Tahap 1: Pemahaman & Eksplorasi Data
* **`[1] Load/Pilih Dataset`**  
  Membaca dan memuat file `.csv` secara dinamis. Anda bisa melihat 5 baris pertama dataset aktif atau memilih file dataset lain di direktori kerja saat ini.
* **`[2] Cek Missing Value`**  
  Memeriksa apakah terdapat nilai yang kosong (*NaN/Null*) pada setiap kolom dataset untuk memastikan kebersihan data sebelum dilatih.
* **`[3] Cek Duplikasi`**  
  Menghitung jumlah data pasien yang identik/duplikat dan menampilkan indeks baris yang mengalami duplikasi.
* **`[4] Preprocessing (Hapus Duplikat)`**  
  Membersihkan data dengan membuang baris yang duplikat dari dataset aktif agar tidak terjadi bias saat pelatihan model.
* **`[5] Heatmap Korelasi`**  
  Menampilkan grafik korelasi antarkolom menggunakan visualisasi matriks panas (*Heatmap*) dari Seaborn dan secara otomatis menyimpan hasilnya sebagai file `output_visualisasi/heatmap_korelasi.png`.

### ⚙️ Tahap 2: Pembagian & Transformasi Data
* **`[6] Pisah X dan y`**  
  Memisahkan data menjadi dua bagian: **X (Fitur/Karakteristik Pasien)** yang berisi 13 indikator medis, dan **y (Target/Label)** yaitu kolom output (`0` untuk sehat, `1` untuk penyakit jantung).
* **`[7] StandardScaler`**  
  Melakukan standarisasi data fitur agar memiliki rata-rata (*mean*) 0 dan standar deviasi (*std*) 1.
* **`[8] Train-Test Split 80:20`**  
  Membagi data terstandarisasi menjadi **80% Data Pelatihan (Train)** dan **20% Data Uji (Test)**.

### 🧠 Tahap 3: Model Naive Bayes & Evaluasi (Holdout Split)
* **`[9] Inisialisasi Gaussian Naive Bayes`**  
  Mempersiapkan struktur objek model klasifikasi Gaussian Naive Bayes.
* **`[10] Training Model`**  
  Melatih (*fitting*) model menggunakan data latihan `X_train` dan label aktual `y_train`.
* **`[11] Prediksi pada Test Set`**  
  Membuat prediksi diagnosis kelas pasien pada data uji `X_test`.
* **`[12] Evaluasi: Accuracy`**  
  Menghitung persentase keakuratan prediksi model secara keseluruhan pada data uji.
* **`[13] Evaluasi: Precision`**  
  Mengukur keakuratan model dalam memprediksi kelas positif (pasien sakit jantung) dari keseluruhan prediksi positif yang dihasilkan.
* **`[14] Evaluasi: Recall`**  
  Mengukur kemampuan model dalam menemukan kembali seluruh pasien yang secara aktual menderita penyakit jantung.
* **`[15] Evaluasi: F1-score`**  
  Nilai rata-rata harmonis antara presisi dan recall.
* **`[16] Classification Report`**  
  Menampilkan laporan ringkasan seluruh metrik evaluasi (Precision, Recall, F1-Score, dan Support) untuk masing-masing kelas (0 dan 1).
* **`[17] Confusion Matrix`**  
  Menampilkan grafik matriks kebingungan holdout split dan otomatis menyimpan file grafiknya sebagai `output_visualisasi/confusion_matrix_holdout.png`.

### 🧪 Tahap 4: Pengujian Kasus Baru & Validasi Lanjut
* **`[18] Prediksi Pasien Baru (Interaktif)`**  
  Melakukan simulasi prediksi menggunakan data medis pasien baru. Anda dapat memilih menggunakan **Data Contoh** atau **Input Manual Interaktif** di mana Anda memasukkan nilai satu per satu dengan panduan tipe data.
* **`[19] Stratified K-Fold Cross Validation`**  
  Teknik validasi silang (5 lipatan) untuk memastikan performa model stabil di seluruh bagian data.
* **`[20] Visualisasi Confusion Matrix K-Fold`**  
  Menampilkan akumulasi matriks kebingungan dari kelima lipatan validasi silang (K-Fold) dan menyimpan grafiknya sebagai `output_visualisasi/confusion_matrix_kfold.png`.
* **`[21] Benchmark Model Lain`**  
  Melatih dan membandingkan performa model *Gaussian Naive Bayes*, *Logistic Regression*, *Decision Tree*, *Random Forest*, dan *K-Nearest Neighbors* di dataset aktif.
* **`[22] Simpan Model & Scaler`**  
  Mengekspor objek model klasifikasi dan StandardScaler terlatih ke folder `models/` dalam format file serialization `.pkl` menggunakan Pickle.

---

## 🚀 Cara Menjalankan

Jalankan skrip utama menggunakan terminal/command prompt:

```bash
python bagusganteng.py
```

*Gunakan tombol angka **0-22** sesuai panduan menu interaktif di layar terminal untuk mengeksplorasi setiap tahapan machine learning.*
