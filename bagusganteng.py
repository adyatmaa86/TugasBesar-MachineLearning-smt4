import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Aktifkan warna ANSI di Windows Command Prompt / PowerShell
if os.name == "nt":
    os.system("color")

# Warna ANSI untuk mempercantik terminal
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
RESET = "\033[0m"

# Fallback untuk display jika tidak dijalankan di Jupyter/Colab
try:
    from IPython.display import display
except ImportError:
    display = print

# Definisikan nama dataset aktif
data_name = "heart.csv"


# Fungsi untuk menyiapkan data dan melatih model
def prepare_data_and_model(filepath="heart.csv"):
    global data, data_original, data_clean, X, y, scaler, X_scaled
    global X_train, X_test, y_train, y_test, model, y_pred
    global accuracies_kf, precisions_kf, recalls_kf, f1_scores_kf, confusion_matrices_kf
    global mean_accuracy_kf, mean_precision_kf, mean_recall_kf, mean_f1_kf, sum_cm_kf, results_df_kf
    global jumlah_duplikat_awal

    data = pd.read_csv(filepath)
    data_original = data.copy()

    # Simpan info duplikasi sebelum dihapus
    jumlah_duplikat_awal = data.duplicated().sum()

    # Preprocessing (Hapus duplikat)
    data_clean = data.copy()
    if jumlah_duplikat_awal > 0:
        data_clean.drop_duplicates(inplace=True)

    # Pisah X dan y
    X = data_clean.drop("output", axis=1)
    y = data_clean["output"]

    # StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split 80:20
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Inisialisasi dan Training Model
    model = GaussianNB()
    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Precompute Stratified K-Fold (5 splits) di background
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accuracies_kf = []
    precisions_kf = []
    recalls_kf = []
    f1_scores_kf = []
    confusion_matrices_kf = []

    for fold, (train_index, test_index) in enumerate(skf.split(X_scaled, y)):
        X_train_fold, X_test_fold = X_scaled[train_index], X_scaled[test_index]
        y_train_fold, y_test_fold = y.iloc[train_index], y.iloc[test_index]

        model_fold = GaussianNB()
        model_fold.fit(X_train_fold, y_train_fold)
        y_pred_fold = model_fold.predict(X_test_fold)

        accuracies_kf.append(accuracy_score(y_test_fold, y_pred_fold))
        precisions_kf.append(precision_score(y_test_fold, y_pred_fold, zero_division=0))
        recalls_kf.append(recall_score(y_test_fold, y_pred_fold, zero_division=0))
        f1_scores_kf.append(f1_score(y_test_fold, y_pred_fold, zero_division=0))
        confusion_matrices_kf.append(confusion_matrix(y_test_fold, y_pred_fold))

    mean_accuracy_kf = np.mean(accuracies_kf)
    mean_precision_kf = np.mean(precisions_kf)
    mean_recall_kf = np.mean(recalls_kf)
    mean_f1_kf = np.mean(f1_scores_kf)
    sum_cm_kf = np.sum(confusion_matrices_kf, axis=0)

    results_df_kf = pd.DataFrame(
        {
            "Iterasi Validasi": [f"Fold {i+1}" for i in range(len(accuracies_kf))]
            + ["Rata-rata (Mean)"],
            "Akurasi (%)": [f"{a*100:.2f}" for a in accuracies_kf]
            + [f"{mean_accuracy_kf*100:.2f}"],
            "Presisi (%)": [f"{p*100:.2f}" for p in precisions_kf]
            + [f"{mean_precision_kf*100:.2f}"],
            "Recall (%)": [f"{r*100:.2f}" for r in recalls_kf]
            + [f"{mean_recall_kf*100:.2f}"],
            "F1-Score (%)": [f"{f*100:.2f}" for f in f1_scores_kf]
            + [f"{mean_f1_kf*100:.2f}"],
        }
    )


# Panggil loading awal menggunakan default dataset
prepare_data_and_model(data_name)


def bersihkan_layar():
    os.system("cls" if os.name == "nt" else "clear")


def tampilkan_menu():
    bersihkan_layar()
    print(GREEN + "╔" + "═"*52 + "╗" + RESET)
    print(GREEN + "║" + BOLD + YELLOW + "    KELOMPOK  3  " + RESET + GREEN + "│" + BOLD + CYAN + "  Klasifikasi Penyakit Jantung    " + RESET + GREEN + "║" + RESET)
    print(GREEN + "╠" + "═"*52 + "╣" + RESET)
    print(GREEN + "║" + BOLD + MAGENTA + "    MENU PEMBELAJARAN MESIN (KLASIFIKASI JANTUNG)   " + RESET + GREEN + "║" + RESET)
    print(GREEN + "╠" + "─"*52 + "╣" + RESET)
    print(GREEN + "║" + YELLOW + "  [1]  " + RESET + "Load/Pilih Dataset                           " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [2]  " + RESET + "Cek Missing Value                            " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [3]  " + RESET + "Cek Duplikasi                                " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [4]  " + RESET + "Preprocessing (Hapus Duplikat)               " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [5]  " + RESET + "Heatmap Korelasi                             " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [6]  " + RESET + "Pisah X dan y                                " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [7]  " + RESET + "StandardScaler                               " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [8]  " + RESET + "Train-Test Split 80:20                       " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [9]  " + RESET + "Inisialisasi Gaussian Naive Bayes            " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [10] " + RESET + "Training Model                               " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [11] " + RESET + "Prediksi pada Test Set                       " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [12] " + RESET + "Evaluasi: Accuracy                           " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [13] " + RESET + "Evaluasi: Precision                          " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [14] " + RESET + "Evaluasi: Recall                             " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [15] " + RESET + "Evaluasi: F1-score                           " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [16] " + RESET + "Classification Report                        " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [17] " + RESET + "Confusion Matrix                             " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [18] " + RESET + "Prediksi Pasien Baru (Interaktif)            " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [19] " + RESET + "Stratified K-Fold Cross Validation           " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [20] " + RESET + "Visualisasi Confusion Matrix K-Fold          " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [21] " + RESET + "Benchmark Model Lain                         " + GREEN + "║" + RESET)
    print(GREEN + "║" + YELLOW + "  [22] " + RESET + "Simpan Model & Scaler                        " + GREEN + "║" + RESET)
    print(GREEN + "╠" + "─"*52 + "╣" + RESET)
    print(GREEN + "║" + RED + "  [0]  " + RESET + "Keluar                                       " + GREEN + "║" + RESET)
    print(GREEN + "╚" + "═"*52 + "╝" + RESET)


while True:
    tampilkan_menu()
    pilihan = input(BOLD + CYAN + "Pilih menu (0-22): " + RESET).strip()

    print("\n" + CYAN + "=" * 60 + RESET)
    if pilihan == "1":
        print(BOLD + GREEN + "[1] Load/Pilih Dataset:" + RESET)
        print(f"Dataset Aktif: {BOLD + YELLOW}{data_name}{RESET}")
        print(
            f"Total Data: {BOLD + YELLOW}{data_original.shape[0]} baris{RESET} x {BOLD + YELLOW}{data_original.shape[1]} kolom{RESET}"
        )
        print("\nOpsi:")
        print("1. Tampilkan 5 baris pertama dataset aktif")
        print("2. Pilih/Ganti Dataset (.csv di direktori ini)")
        sub_pilihan = input(BOLD + CYAN + "Pilih opsi (1-2): " + RESET).strip()
        if sub_pilihan == "2":
            files = [f for f in os.listdir(".") if f.endswith(".csv")]
            if not files:
                print(
                    BOLD
                    + RED
                    + "Tidak ditemukan file .csv di direktori saat ini."
                    + RESET
                )
            else:
                print("\nFile .csv yang tersedia:")
                for idx, file in enumerate(files):
                    print(f"[{idx+1}] {file}")
                try:
                    file_idx = (
                        int(
                            input(
                                BOLD + CYAN + f"Pilih file (1-{len(files)}): " + RESET
                            ).strip()
                        )
                        - 1
                    )
                    if 0 <= file_idx < len(files):
                        selected_file = files[file_idx]
                        print(
                            YELLOW + f"Memuat dataset baru: {selected_file}..." + RESET
                        )
                        prepare_data_and_model(selected_file)
                        data_name = selected_file
                        print(
                            GREEN
                            + "Dataset berhasil diperbarui dan model dilatih ulang!"
                            + RESET
                        )
                    else:
                        print(BOLD + RED + "Pilihan tidak valid." + RESET)
                except ValueError:
                    print(BOLD + RED + "Input harus berupa angka." + RESET)
        else:
            print("\n5 Baris Pertama dari Dataset:")
            display(data_original.head())

    elif pilihan == "2":
        print(BOLD + GREEN + "[2] Cek Missing Value:" + RESET)
        print("Jumlah Nilai Hilang per Kolom:")
        display(data_original.isnull().sum())

    elif pilihan == "3":
        print(BOLD + GREEN + "[3] Cek Duplikasi:" + RESET)
        print("Jumlah Baris Duplikat:", BOLD + RED + str(jumlah_duplikat_awal) + RESET)
        if jumlah_duplikat_awal > 0:
            print("\nBaris yang terdeteksi duplikat:")
            duplikat_semua = data_original[data_original.duplicated(keep=False)]
            display(duplikat_semua)

    elif pilihan == "4":
        print(BOLD + GREEN + "[4] Preprocessing (Hapus Duplikat):" + RESET)
        if jumlah_duplikat_awal > 0:
            print(
                f"Baris Duplikat ({jumlah_duplikat_awal} baris) telah dideteksi dan dihapus."
            )
            print(f"Jumlah baris awal: {data_original.shape[0]}")
            print(f"Jumlah baris setelah pembersihan: {data_clean.shape[0]}")
        else:
            print("Tidak ditemukan baris duplikat. Dataset bersih.")

    elif pilihan == "5":
        print(BOLD + GREEN + "[5] Heatmap Korelasi:" + RESET)
        print(
            YELLOW
            + "Menampilkan Heatmap Korelasi... (Tutup jendela grafik untuk kembali ke menu)"
            + RESET
        )
        os.makedirs("output_visualisasi", exist_ok=True)
        plt.figure(figsize=(12, 10))
        sns.heatmap(data_clean.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Heatmap Korelasi Fitur")
        plt.savefig("output_visualisasi/heatmap_korelasi.png", bbox_inches="tight")
        print(
            GREEN
            + "Visualisasi otomatis disimpan di 'output_visualisasi/heatmap_korelasi.png'"
            + RESET
        )
        plt.show()

    elif pilihan == "6":
        print(BOLD + GREEN + "[6] Pisah X (Fitur) dan y (Target):" + RESET)
        print("Bentuk X (Fitur):", X.shape)
        print("Bentuk y (Target):", y.shape)
        print("\nContoh 5 baris pertama X:")
        display(X.head())
        print("\nContoh 5 baris pertama y:")
        display(y.head())

    elif pilihan == "7":
        print(BOLD + GREEN + "[7] StandardScaler:" + RESET)
        print("Fitur telah diskalakan menggunakan StandardScaler.")
        print("\n5 Baris Pertama Fitur Terstandarisasi:")
        display(pd.DataFrame(X_scaled, columns=X.columns).head())

    elif pilihan == "8":
        print(BOLD + GREEN + "[8] Train-Test Split (80:20):" + RESET)
        print("Data berhasil dibagi dengan rasio 80% Train dan 20% Test.")
        print("Bentuk X_train:", X_train.shape)
        print("Bentuk X_test:", X_test.shape)
        print("Bentuk y_train:", y_train.shape)
        print("Bentuk y_test:", y_test.shape)

    elif pilihan == "9":
        print(BOLD + GREEN + "[9] Inisialisasi Gaussian Naive Bayes:" + RESET)
        print("Model terinisialisasi: ", model)

    elif pilihan == "10":
        print(BOLD + GREEN + "[10] Training Model:" + RESET)
        print(
            "Model Gaussian Naive Bayes telah berhasil dilatih dengan data X_train dan y_train."
        )

    elif pilihan == "11":
        print(BOLD + GREEN + "[11] Prediksi pada Test Set:" + RESET)
        print("Prediksi kelas target pada data uji (X_test) berhasil dilakukan.")
        print("Contoh 10 hasil prediksi pertama:", y_pred[:10])
        print("Contoh 10 label aktual pertama:", y_test.values[:10])

    elif pilihan == "12":
        print(BOLD + GREEN + "[12] Evaluasi: Accuracy" + RESET)
        akurasi = accuracy_score(y_test, y_pred)
        print(
            f"Akurasi Model: {BOLD + YELLOW}{akurasi:.4f}{RESET} ({BOLD + YELLOW}{akurasi * 100:.2f}%{RESET})"
        )

    elif pilihan == "13":
        print(BOLD + GREEN + "[13] Evaluasi: Precision" + RESET)
        presisi = precision_score(y_test, y_pred)
        print(f"Presisi Model: {BOLD + YELLOW}{presisi:.4f}{RESET}")

    elif pilihan == "14":
        print(BOLD + GREEN + "[14] Evaluasi: Recall" + RESET)
        recall = recall_score(y_test, y_pred)
        print(f"Recall Model: {BOLD + YELLOW}{recall:.4f}{RESET}")

    elif pilihan == "15":
        print(BOLD + GREEN + "[15] Evaluasi: F1-score" + RESET)
        f1 = f1_score(y_test, y_pred)
        print(f"F1-score Model: {BOLD + YELLOW}{f1:.4f}{RESET}")

    elif pilihan == "16":
        print(BOLD + GREEN + "[16] Classification Report:" + RESET)
        print(classification_report(y_test, y_pred))

    elif pilihan == "17":
        print(BOLD + GREEN + "[17] Confusion Matrix:" + RESET)
        cm = confusion_matrix(y_test, y_pred)
        print("Tabel Confusion Matrix:")
        display(
            pd.DataFrame(
                cm, index=["Aktual 0", "Aktual 1"], columns=["Prediksi 0", "Prediksi 1"]
            )
        )
        print(
            YELLOW
            + "\nMenampilkan plot Confusion Matrix... (Tutup jendela grafik untuk kembali)"
            + RESET
        )
        os.makedirs("output_visualisasi", exist_ok=True)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Prediksi 0", "Prediksi 1"],
            yticklabels=["Aktual 0", "Aktual 1"],
        )
        plt.title("Matriks Kebingungan")
        plt.xlabel("Label Prediksi")
        plt.ylabel("Label Aktual")
        plt.savefig(
            "output_visualisasi/confusion_matrix_holdout.png", bbox_inches="tight"
        )
        print(
            GREEN
            + "Visualisasi otomatis disimpan di 'output_visualisasi/confusion_matrix_holdout.png'"
            + RESET
        )
        plt.show()

    elif pilihan == "18":
        print(BOLD + GREEN + "[18] Prediksi Pasien Baru:" + RESET)
        print("1. Gunakan Data Contoh (Pasien dengan Penyakit Jantung)")
        print("2. Input Data Pasien Secara Manual (Interaktif)")
        sub_pilihan = input(BOLD + CYAN + "Pilih opsi (1-2): " + RESET).strip()

        if sub_pilihan == "2":
            print(YELLOW + "\nSilakan masukkan data klinis pasien baru:" + RESET)

            def get_input(prompt, val_type=float, default=None, options=None):
                while True:
                    prompt_str = f"{prompt} "
                    if options:
                        prompt_str += f"({'/'.join(map(str, options))}) "
                    if default is not None:
                        prompt_str += f"[Default: {default}]: "
                    else:
                        prompt_str += ": "

                    val = input(prompt_str).strip()
                    if val == "" and default is not None:
                        return default
                    try:
                        val = val_type(val)
                        if options and val not in options:
                            print(
                                BOLD
                                + RED
                                + f"Nilai harus salah satu dari: {options}"
                                + RESET
                            )
                            continue
                        return val
                    except ValueError:
                        print(
                            BOLD
                            + RED
                            + f"Input tidak valid. Harap masukkan tipe data yang benar."
                            + RESET
                        )

            age = get_input("Masukkan Umur Pasien", int, 55)
            sex = get_input("Masukkan Jenis Kelamin", int, 1, [0, 1])
            cp = get_input("Tipe Nyeri Dada / Chest Pain Type", int, 0, [0, 1, 2, 3])
            trtbps = get_input("Tekanan Darah Istirahat (trtbps dalam mm Hg)", int, 120)
            chol = get_input("Kolesterol Serum (chol dalam mg/dl)", int, 230)
            fbs = get_input("Kadar Gula Darah Puasa > 120 mg/dl (fbs)", int, 0, [0, 1])
            restecg = get_input("Hasil EKG Istirahat (restecg)", int, 1, [0, 1, 2])
            thalachh = get_input("Detak Jantung Maksimum (thalachh)", int, 150)
            exng = get_input("Angina Akibat Olahraga (exng)", int, 0, [0, 1])
            oldpeak = get_input("ST Depression (oldpeak)", float, 1.0)
            slp = get_input("Kemiringan Segmen ST (slp)", int, 2, [0, 1, 2])
            caa = get_input(
                "Jumlah Pembuluh Darah Utama (caa)", int, 0, [0, 1, 2, 3, 4]
            )
            thall = get_input("Tingkat Thalassemia (thall)", int, 2, [0, 1, 2, 3])

            pasien_baru_data = pd.DataFrame(
                [
                    {
                        "age": age,
                        "sex": sex,
                        "cp": cp,
                        "trtbps": trtbps,
                        "chol": chol,
                        "fbs": fbs,
                        "restecg": restecg,
                        "thalachh": thalachh,
                        "exng": exng,
                        "oldpeak": oldpeak,
                        "slp": slp,
                        "caa": caa,
                        "thall": thall,
                    }
                ],
                columns=X.columns,
            )
        else:
            pasien_baru_data = pd.DataFrame(
                [
                    {
                        "age": 55,
                        "sex": 1,
                        "cp": 0,
                        "trtbps": 120,
                        "chol": 230,
                        "fbs": 0,
                        "restecg": 1,
                        "thalachh": 150,
                        "exng": 0,
                        "oldpeak": 1.0,
                        "slp": 2,
                        "caa": 0,
                        "thall": 2,
                    }
                ],
                columns=X.columns,
            )
        print("\nData Pasien Baru:")
        display(pasien_baru_data)

        # Skalakan data pasien baru menggunakan scaler yang sudah dilatih
        pasien_baru_scaled = scaler.transform(pasien_baru_data)

        # Lakukan prediksi
        prediksi_pasien_baru = model.predict(pasien_baru_scaled)

        print("\nHasil Prediksi:")
        if prediksi_pasien_baru[0] == 1:
            print(
                BOLD
                + RED
                + "-> Model memprediksi bahwa pasien baru kemungkinan memiliki penyakit jantung."
                + RESET
            )
        else:
            print(
                BOLD
                + GREEN
                + "-> Model memprediksi bahwa pasien baru kemungkinan TIDAK memiliki penyakit jantung."
                + RESET
            )

    elif pilihan == "19":
        print(BOLD + GREEN + "[19] Stratified K-Fold Cross Validation:" + RESET)

        for fold in range(len(accuracies_kf)):
            print(f"\n--- Fold {fold+1} ---")
            print(f"Akurasi: {accuracies_kf[fold]:.4f}")
            print(f"Presisi: {precisions_kf[fold]:.4f}")
            print(f"Recall: {recalls_kf[fold]:.4f}")
            print(f"F1-score: {f1_scores_kf[fold]:.4f}")
            print("Matriks Kebingungan:\n", confusion_matrices_kf[fold])

        print("\n--- Hasil Rata-rata K-Fold Validasi ---")
        print(f"Akurasi Rata-rata: {mean_accuracy_kf:.4f}")
        print(f"Presisi Rata-rata: {mean_precision_kf:.4f}")
        print(f"Recall Rata-rata: {mean_recall_kf:.4f}")
        print(f"F1-score Rata-rata: {mean_f1_kf:.4f}")

        print("\nMatriks Kebingungan Total dari Semua Fold:\n", sum_cm_kf)

        print("\nTabel Hasil Ringkasan:")
        display(results_df_kf)

    elif pilihan == "20":
        print(BOLD + GREEN + "[20] Visualisasi Confusion Matrix K-Fold:" + RESET)
        print(
            YELLOW
            + "\nMenampilkan plot Confusion Matrix K-Fold... (Tutup grafik untuk kembali)"
            + RESET
        )
        os.makedirs("output_visualisasi", exist_ok=True)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            sum_cm_kf,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Prediksi 0", "Prediksi 1"],
            yticklabels=["Aktual 0", "Aktual 1"],
        )
        plt.title("Matriks Kebingungan Total dari Validasi K-Fold")
        plt.xlabel("Label Prediksi")
        plt.ylabel("Label Aktual")
        plt.savefig(
            "output_visualisasi/confusion_matrix_kfold.png", bbox_inches="tight"
        )
        print(
            GREEN
            + "Visualisasi otomatis disimpan di 'output_visualisasi/confusion_matrix_kfold.png'"
            + RESET
        )
        plt.show()

    elif pilihan == "21":
        print(BOLD + GREEN + "[21] Benchmark Model Lain:" + RESET)
        print("Melatih dan membandingkan beberapa model klasifikasi...")

        models = {
            "Gaussian Naive Bayes": GaussianNB(),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(),
        }

        benchmark_results = []
        for name, clf in models.items():
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            acc = accuracy_score(y_test, preds) * 100
            prec = precision_score(y_test, preds, zero_division=0) * 100
            rec = recall_score(y_test, preds, zero_division=0) * 100
            f1 = f1_score(y_test, preds, zero_division=0) * 100
            benchmark_results.append(
                {
                    "Model": name,
                    "Akurasi (%)": f"{acc:.2f}",
                    "Presisi (%)": f"{prec:.2f}",
                    "Recall (%)": f"{rec:.2f}",
                    "F1-score (%)": f"{f1:.2f}",
                }
            )

        benchmark_df = pd.DataFrame(benchmark_results)
        print("\nTabel Perbandingan Performa Model (Holdout 80:20):")
        display(benchmark_df)

    elif pilihan == "22":
        print(BOLD + GREEN + "[22] Simpan Model & Scaler:" + RESET)
        try:
            os.makedirs("models", exist_ok=True)
            with open("models/gaussian_nb_model.pkl", "wb") as f:
                pickle.dump(model, f)
            with open("models/scaler.pkl", "wb") as f:
                pickle.dump(scaler, f)
            print(
                GREEN
                + "Model berhasil disimpan di 'models/gaussian_nb_model.pkl'"
                + RESET
            )
            print(GREEN + "Scaler berhasil disimpan di 'models/scaler.pkl'" + RESET)
        except Exception as e:
            print(BOLD + RED + f"Gagal menyimpan model: {e}" + RESET)

    elif pilihan == "0":
        print(
            BOLD + MAGENTA + "Keluar dari program. Sampai jumpa Ceo Adyatma86!" + RESET
        )
        break

    else:
        print(
            BOLD
            + RED
            + "Pilihan tidak valid. Silakan masukkan angka antara 0-22."
            + RESET
        )
    print(CYAN + "=" * 60 + RESET)
    input("\nTekan Enter untuk kembali ke menu...")
