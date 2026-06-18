import os
import sys
import pickle
import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB

from utils import (
    CYAN, GREEN, YELLOW, RED, MAGENTA, PINK, BOLD, RESET,
    bersihkan_layar, cetak_header, cetak_subheader, cetak_df, get_numeric_input, display
)
from preprocessing import Preprocessor
from models import benchmark_models, benchmark_with_tuning, GRID_SEARCHES, gridsearch_model
from evaluation import (
    evaluasi_model, kfold_evaluate, kfold_summary_table,
    compute_roc_auc, benchmark_roc_auc,
    feature_importance_rf, select_k_best, rfe_selection,
    compare_datasets
)
import visualization as vis

DATA_NAME = "heart.csv"
prep = Preprocessor()
prep.load_data(DATA_NAME)


LEBAR_MENU = 60


def menu_line(nomor, teks, warna=YELLOW):
    prefix = f"  [{nomor}]" + (" " if nomor >= 10 else "  ")
    isi = prefix + " " + teks
    padding = LEBAR_MENU - len(isi)
    return GREEN + "║" + warna + isi + " " * padding + GREEN + "║" + RESET


def tampilkan_menu():
    bersihkan_layar()
    print(GREEN + "╔" + "═" * LEBAR_MENU + "╗" + RESET)
    print(GREEN + "║" + BOLD + YELLOW + "        KELOMPOK 3  " + RESET + GREEN + "│" + BOLD + CYAN + "  Klasifikasi Penyakit Jantung" + " " * 9 + RESET + GREEN + "║" + RESET)
    print(GREEN + "╠" + "═" * LEBAR_MENU + "╣" + RESET)
    print(GREEN + "║" + BOLD + MAGENTA + "          MENU KLASIFIKASI JANTUNG (Enhanced)" + " " * 15 + RESET + GREEN + "║" + RESET)
    print(GREEN + "╠" + "─" * LEBAR_MENU + "╣" + RESET)
    items = [
        (1, "Muat/Pilih Dataset"),
        (2, "Cek Missing Value"),
        (3, "Cek Duplikasi"),
        (4, "Preprocessing (Hapus Duplikat)"),
        (5, "Deteksi & Penanganan Outlier"),
        (6, "Cek Ketidakseimbangan Kelas & SMOTE"),
        (7, "Heatmap Korelasi"),
        (8, "Visualisasi EDA (Distribusi + Boxplot)"),
        (9, "Pisah X dan y"),
        (10, "StandardScaler"),
        (11, "Pembagian Train-Test 80:20"),
        (12, "Inisialisasi & Pelatihan Model (GNB)"),
        (13, "Prediksi pada Data Uji"),
        (14, "Evaluasi Lengkap (Semua Metrik + CM)"),
        (15, "Kurva ROC-AUC"),
        (16, "Importansi Fitur & Seleksi Fitur"),
        (17, "Prediksi Pasien Baru (Interaktif)"),
        (18, "Validasi Silang K-Fold Terstratifikasi"),
        (19, "Visualisasi Matriks Kebingungan K-Fold"),
        (20, "Benchmark 5 Model + Penyetelan Parameter"),
        (21, "Perbandingan Dataset (heart vs heart1)"),
        (22, "Simpan Model & Scaler"),
    ]
    for n, t in items:
        print(menu_line(n, t))
    print(GREEN + "╠" + "─" * LEBAR_MENU + "╣" + RESET)
    print(menu_line(0, "Keluar", RED))
    print(GREEN + "╚" + "═" * LEBAR_MENU + "╝" + RESET)


def main():
    model = GaussianNB()
    model.fit(prep.X_train, prep.y_train)
    y_pred = model.predict(prep.X_test)

    while True:
        tampilkan_menu()
        pilihan = input(BOLD + CYAN + "Pilih menu (0-22): " + RESET).strip()

        print("\n" + CYAN + "=" * 60 + RESET)

        if pilihan == "1":
            cetak_subheader("1. Load/Pilih Dataset")
            print(f"Dataset Aktif: {BOLD + YELLOW}{prep.data_name}{RESET}")
            print(f"Total Data: {BOLD + YELLOW}{prep.data_original.shape[0]} baris{RESET} x {BOLD + YELLOW}{prep.data_original.shape[1]} kolom{RESET}")
            print("\nOpsi:")
            print("1. Tampilkan 5 baris pertama dataset aktif")
            print("2. Pilih/Ganti Dataset (.csv di direktori ini)")
            sub = input(BOLD + CYAN + "Pilih opsi (1-2): " + RESET).strip()
            if sub == "2":
                files = [f for f in os.listdir(".") if f.endswith(".csv")]
                if not files:
                    print(BOLD + RED + "Tidak ditemukan file .csv." + RESET)
                else:
                    print("\nFile .csv tersedia:")
                    for idx, f in enumerate(files):
                        print(f"[{idx + 1}] {f}")
                    try:
                        idx = int(input(BOLD + CYAN + f"Pilih file (1-{len(files)}): " + RESET).strip()) - 1
                        if 0 <= idx < len(files):
                            selected = files[idx]
                            print(YELLOW + f"Memuat: {selected}..." + RESET)
                            prep.load_data(selected)
                            model = GaussianNB()
                            model.fit(prep.X_train, prep.y_train)
                            y_pred = model.predict(prep.X_test)
                            print(GREEN + "Dataset & model berhasil diperbarui!" + RESET)
                        else:
                            print(BOLD + RED + "Pilihan tidak valid." + RESET)
                    except ValueError:
                        print(BOLD + RED + "Input harus angka." + RESET)
            else:
                print("\n5 Baris Pertama:")
                display(prep.data_original.head())

        elif pilihan == "2":
            cetak_subheader("2. Cek Missing Value")
            mv = prep.data_original.isnull().sum()
            if mv.sum() == 0:
                print(GREEN + "Tidak ada missing value." + RESET)
            else:
                display(mv[mv > 0])

        elif pilihan == "3":
            cetak_subheader("3. Cek Duplikasi")
            print("Jumlah Baris Duplikat:", BOLD + RED + str(prep.jumlah_duplikat_awal) + RESET)
            if prep.jumlah_duplikat_awal > 0:
                print("\nBaris duplikat:")
                display(prep.data_original[prep.data_original.duplicated(keep=False)])

        elif pilihan == "4":
            cetak_subheader("4. Preprocessing (Hapus Duplikat)")
            if prep.jumlah_duplikat_awal > 0:
                print(f"Duplikat ({prep.jumlah_duplikat_awal} baris) telah dihapus.")
                print(f"Awal: {prep.data_original.shape[0]} baris -> Bersih: {prep.data_clean.shape[0]} baris")
            else:
                print("Tidak ada duplikat. Dataset bersih.")

        elif pilihan == "5":
            cetak_subheader("5. Deteksi & Treatment Outlier")
            outliers = prep.detect_all_outliers()
            if not outliers:
                print(GREEN + "Tidak terdeteksi outlier pada dataset." + RESET)
            else:
                print(f"Ditemukan {sum(outliers.values())} outlier pada {len(outliers)} kolom:")
                for col, n in outliers.items():
                    pct = n / prep.data_clean.shape[0] * 100
                    print(f"  - {col}: {n} ({pct:.1f}%)")
                print("\nOpsi:")
                print("1. Terapkan Capping (IQR) pada outlier")
                print("2. Kembali (tanpa perubahan)")
                sub = input(BOLD + CYAN + "Pilih (1-2): " + RESET).strip()
                if sub == "1":
                    prep.apply_outlier_capping()
                    model.fit(prep.X_train, prep.y_train)
                    y_pred = model.predict(prep.X_test)
                    print(GREEN + "Outlier telah di-capping. Data & model diperbarui!" + RESET)

        elif pilihan == "6":
            cetak_subheader("6. Cek Imbalanced Class & SMOTE")
            imbalanced, counts, ratio = prep.check_imbalance()
            print("Distribusi Kelas:")
            for cls, cnt in counts.items():
                bar = "█" * int(cnt / max(counts.values()) * 30)
                print(f"  Kelas {cls}: {cnt} ({cnt / sum(counts.values()) * 100:.1f}%) {bar}")
            print(f"\nRasio Minoritas/Majoritas: {ratio:.3f}")
            if imbalanced:
                print(YELLOW + f"Dataset terindikasi IMBANG (ratio < 0.8)!" + RESET)
                print("\nOpsi:")
                print("1. Terapkan SMOTE (resample data training)")
                print("2. Kembali")
                sub = input(BOLD + CYAN + "Pilih (1-2): " + RESET).strip()
                if sub == "1":
                    prep.apply_smote()
                    model.fit(prep.X_train, prep.y_train)
                    y_pred = model.predict(prep.X_test)
                    print(GREEN + "SMOTE berhasil diterapkan. Model dilatih ulang!" + RESET)
                    counts_new = prep.y_train.value_counts()
                    print("Distribusi setelah SMOTE:")
                    for cls, cnt in counts_new.items():
                        print(f"  Kelas {cls}: {cnt}")
            else:
                print(GREEN + "Dataset sudah seimbang. Tidak perlu SMOTE." + RESET)

        elif pilihan == "7":
            cetak_subheader("7. Heatmap Korelasi")
            print(YELLOW + "Menampilkan Heatmap Korelasi... (tutup grafik untuk kembali)" + RESET)
            vis.heatmap_korelasi(prep.data_clean)

        elif pilihan == "8":
            cetak_subheader("8. EDA Visualizations")
            print("Pilih visualisasi:")
            print("1. Distribusi Fitur per Kelas (Histogram)")
            print("2. Boxplot Fitur vs Kelas Target")
            print("3. Pairplot (fitur terpilih)")
            print("4. Semua EDA (lengkap)")
            sub = input(BOLD + CYAN + "Pilih (1-4): " + RESET).strip()
            if sub == "1":
                vis.plot_distribusi_per_fitur(prep.data_clean)
            elif sub == "2":
                vis.plot_boxplot_per_fitur(prep.data_clean)
            elif sub == "3":
                vis.plot_pairplot(prep.data_clean)
            elif sub == "4":
                vis.plot_eda_report(prep.data_clean)
            else:
                print(BOLD + RED + "Pilihan tidak valid." + RESET)

        elif pilihan == "9":
            cetak_subheader("9. Pisah X (Fitur) dan y (Target)")
            print(f"Bentuk X (Fitur): {prep.X.shape}")
            print(f"Bentuk y (Target): {prep.y.shape}")
            print("\n5 baris pertama X:")
            display(prep.X.head())
            print("\n5 baris pertama y:")
            display(prep.y.head())

        elif pilihan == "10":
            cetak_subheader("10. StandardScaler")
            print("Fitur telah diskalakan.")
            print("\n5 Baris Pertama Fitur Ternormalisasi:")
            display(pd.DataFrame(prep.X_scaled, columns=prep.X.columns).head())

        elif pilihan == "11":
            cetak_subheader("11. Train-Test Split 80:20")
            print(f"X_train: {prep.X_train.shape}")
            print(f"X_test:  {prep.X_test.shape}")
            print(f"y_train: {prep.y_train.shape}")
            print(f"y_test:  {prep.y_test.shape}")

        elif pilihan == "12":
            cetak_subheader("12. Inisialisasi & Training Model (GNB)")
            model.fit(prep.X_train, prep.y_train)
            y_pred = model.predict(prep.X_test)
            print(f"Model: {BOLD + YELLOW}{type(model).__name__}{RESET}")
            print(GREEN + "Model berhasil dilatih!" + RESET)

        elif pilihan == "13":
            cetak_subheader("13. Prediksi pada Test Set")
            print("10 hasil prediksi pertama:", y_pred[:10])
            print("10 label aktual pertama: ", prep.y_test.values[:10])

        elif pilihan == "14":
            cetak_subheader("14. Evaluasi Lengkap")
            res = evaluasi_model(prep.y_test, y_pred)
            print(f"Akurasi:  {BOLD + YELLOW}{res['accuracy']:.4f}{RESET} ({res['accuracy'] * 100:.2f}%)")
            print(f"Presisi:  {BOLD + YELLOW}{res['precision']:.4f}{RESET}")
            print(f"Recall:   {BOLD + YELLOW}{res['recall']:.4f}{RESET}")
            print(f"F1-score: {BOLD + YELLOW}{res['f1']:.4f}{RESET}")
            print("\nClassification Report:")
            print(res["classification_report"])
            print("\nConfusion Matrix:")
            cm_df = pd.DataFrame(
                res["confusion_matrix"],
                index=["Aktual 0", "Aktual 1"],
                columns=["Prediksi 0", "Prediksi 1"],
            )
            display(cm_df)
            print(YELLOW + "\nMenampilkan plot Confusion Matrix..." + RESET)
            vis.plot_confusion_matrix(
                res["confusion_matrix"],
                title=f"Confusion Matrix - GNB ({prep.data_name})",
                filename="confusion_matrix_holdout.png",
            )

        elif pilihan == "15":
            cetak_subheader("15. ROC-AUC Curve")
            roc_data = compute_roc_auc(model, prep.X_test, prep.y_test)
            print(f"AUC Score: {BOLD + YELLOW}{roc_data['auc']:.4f}{RESET}")
            print(YELLOW + "Menampilkan Kurva ROC... (tutup grafik untuk kembali)" + RESET)
            single_roc = {f"GNB ({prep.data_name})": roc_data}
            vis.plot_roc_curve(
                single_roc,
                title=f"Kurva ROC - Gaussian Naive Bayes ({prep.data_name})",
                filename="roc_curve_gnb.png",
            )

        elif pilihan == "16":
            cetak_subheader("16. Importansi Fitur & Seleksi Fitur")
            print(f"Fitur dalam dataset: {list(prep.X.columns)}")
            print("\n--- Importansi Fitur (Random Forest) ---")
            fi_df = feature_importance_rf(prep.X_train, prep.y_train, prep.X.columns)
            cetak_df(fi_df)
            vis.plot_feature_importance(fi_df, filename="feature_importance_rf.png")

            print("\n--- Seleksi Fitur ---")
            print("Opsi:")
            print("1. SelectKBest (5 fitur terbaik)")
            print("2. RFE (5 fitur terbaik)")
            print("3. Uji performa dengan SelectKBest vs semua fitur")
            sub = input(BOLD + CYAN + "Pilih (1-3): " + RESET).strip()
            if sub == "1":
                X_tr_sel, X_te_sel, sel_features, _ = select_k_best(
                    prep.X_train, prep.y_train, prep.X_test, prep.X.columns, k=5
                )
                print(f"Fitur terpilih: {GREEN}{sel_features}{RESET}")
            elif sub == "2":
                X_tr_sel, X_te_sel, sel_features, _ = rfe_selection(
                    prep.X_train, prep.y_train, prep.X_test, prep.X.columns, n_features=5
                )
                print(f"Fitur terpilih: {GREEN}{sel_features}{RESET}")
            elif sub == "3":
                print(YELLOW + "Membandingkan performa SelectKBest (k=5) vs semua fitur..." + RESET)
                X_tr_sel, X_te_sel, sel_features, _ = select_k_best(
                    prep.X_train, prep.y_train, prep.X_test, prep.X.columns, k=5
                )
                gnb_all = GaussianNB()
                gnb_all.fit(prep.X_train, prep.y_train)
                acc_all = gnb_all.score(prep.X_test, prep.y_test)

                gnb_sel = GaussianNB()
                gnb_sel.fit(X_tr_sel, prep.y_train)
                acc_sel = gnb_sel.score(X_te_sel, prep.y_test)

                print(f"Fitur terpilih: {GREEN}{sel_features}{RESET}")
                print(f"Akurasi semua fitur: {acc_all * 100:.2f}%")
                print(f"Akurasi 5 fitur terbaik: {acc_sel * 100:.2f}%")
                print(f"Selisih: {(acc_sel - acc_all) * 100:+.2f}%")

        elif pilihan == "17":
            cetak_subheader("17. Prediksi Pasien Baru")
            print("1. Gunakan Data Contoh")
            print("2. Input Data Pasien Manual")
            sub = input(BOLD + CYAN + "Pilih (1-2): " + RESET).strip()

            if sub == "2":
                age = get_numeric_input("Umur Pasien", int, 55)
                sex = get_numeric_input("Jenis Kelamin", int, 1, [0, 1])
                cp = get_numeric_input("Tipe Nyeri Dada (cp)", int, 0, [0, 1, 2, 3])
                trtbps = get_numeric_input("Tekanan Darah (trtbps)", int, 120)
                chol = get_numeric_input("Kolesterol (chol)", int, 230)
                fbs = get_numeric_input("Gula Darah Puasa >120 (fbs)", int, 0, [0, 1])
                restecg = get_numeric_input("EKG Istirahat (restecg)", int, 1, [0, 1, 2])
                thalachh = get_numeric_input("Detak Jantung Maks (thalachh)", int, 150)
                exng = get_numeric_input("Angina Olahraga (exng)", int, 0, [0, 1])
                oldpeak = get_numeric_input("ST Depression (oldpeak)", float, 1.0)
                slp = get_numeric_input("Kemiringan ST (slp)", int, 2, [0, 1, 2])
                caa = get_numeric_input("Jml Pembuluh Darah (caa)", int, 0, [0, 1, 2, 3, 4])
                thall = get_numeric_input("Thalassemia (thall)", int, 2, [0, 1, 2, 3])

                pasien_data = pd.DataFrame([{
                    "age": age, "sex": sex, "cp": cp, "trtbps": trtbps,
                    "chol": chol, "fbs": fbs, "restecg": restecg,
                    "thalachh": thalachh, "exng": exng, "oldpeak": oldpeak,
                    "slp": slp, "caa": caa, "thall": thall,
                }], columns=prep.X.columns)
            else:
                pasien_data = pd.DataFrame([{
                    "age": 55, "sex": 1, "cp": 0, "trtbps": 120,
                    "chol": 230, "fbs": 0, "restecg": 1,
                    "thalachh": 150, "exng": 0, "oldpeak": 1.0,
                    "slp": 2, "caa": 0, "thall": 2,
                }], columns=prep.X.columns)

            print("\nData Pasien Baru:")
            display(pasien_data)
            pasien_scaled = prep.scaler.transform(pasien_data)
            prediksi = model.predict(pasien_scaled)

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(pasien_scaled)[0]
                print(f"\nProbabilitas: Tidak Sakit = {proba[0]*100:.1f}%, Sakit = {proba[1]*100:.1f}%")

            print("\nHasil Prediksi:")
            if prediksi[0] == 1:
                print(BOLD + RED + "-> Pasien kemungkinan memiliki penyakit jantung." + RESET)
            else:
                print(BOLD + GREEN + "-> Pasien kemungkinan TIDAK memiliki penyakit jantung." + RESET)

        elif pilihan == "18":
            cetak_subheader("18. Stratified K-Fold Cross Validation")
            kf = kfold_evaluate(GaussianNB, prep.X_scaled, prep.y, n_splits=5)
            for i in range(5):
                print(f"\n--- Fold {i + 1} ---")
                print(f"Akurasi: {kf['accuracies'][i]:.4f}")
                print(f"Presisi: {kf['precisions'][i]:.4f}")
                print(f"Recall:  {kf['recalls'][i]:.4f}")
                print(f"F1:      {kf['f1_scores'][i]:.4f}")
                print("Confusion Matrix:\n", kf["confusion_matrices"][i])
            print("\n--- Hasil Rata-rata ---")
            print(f"Akurasi: {kf['mean_accuracy']:.4f}")
            print(f"Presisi: {kf['mean_precision']:.4f}")
            print(f"Recall:  {kf['mean_recall']:.4f}")
            print(f"F1:      {kf['mean_f1']:.4f}")
            print("\nTotal Confusion Matrix:\n", kf["sum_cm"])
            print("\nTabel Ringkasan:")
            display(kfold_summary_table(kf))

        elif pilihan == "19":
            cetak_subheader("19. Visualisasi Confusion Matrix K-Fold")
            kf = kfold_evaluate(GaussianNB, prep.X_scaled, prep.y, n_splits=5)
            vis.plot_confusion_matrix(
                kf["sum_cm"],
                title=f"Confusion Matrix Total - K-Fold ({prep.data_name})",
                filename="confusion_matrix_kfold.png",
            )

        elif pilihan == "20":
            cetak_subheader("20. Benchmark 5 Model + Penyetelan Parameter")
            print("\n--- Benchmark 5 Model (Default) ---")
            bench_df, trained_models = benchmark_models(
                prep.X_train, prep.X_test, prep.y_train, prep.y_test
            )
            cetak_df(bench_df, max_rows=10)

            print("\n--- ROC-AUC untuk Semua Model Default ---")
            roc_results = benchmark_roc_auc(trained_models, prep.X_test, prep.y_test)
            for name, rd in roc_results.items():
                print(f"  {name}: AUC = {rd['auc']:.4f}")
            vis.plot_roc_curve(
                roc_results,
                title="Kurva ROC - Perbandingan Semua Model (Default)",
                filename="roc_curve_all_models_default.png",
            )

            print(YELLOW + "\n--- Penyetelan Hyperparameter (GridSearchCV) ---" + RESET)
            print("Model yang dapat disetel:")
            for i, name in enumerate(GRID_SEARCHES.keys(), 1):
                print(f"  {i}. {name}")
            print("  0. Setel SEMUA model (otomatis)")
            sub = input(BOLD + CYAN + "Pilih model yang akan disetel (0-4): " + RESET).strip()

            if sub == "0":
                print(YELLOW + "Menyetel semua model (mungkin butuh waktu)..." + RESET)
                tuned_df = benchmark_with_tuning(
                    prep.X_train, prep.X_test, prep.y_train, prep.y_test
                )
                print(GREEN + "\nPerbandingan Model (Default vs Disetel):" + RESET)
                cetak_df(tuned_df, max_rows=15)
            else:
                try:
                    model_names = list(GRID_SEARCHES.keys())
                    idx = int(sub) - 1
                    if 0 <= idx < len(model_names):
                        name = model_names[idx]
                        print(YELLOW + f"Menyetel {name}..." + RESET)
                        best_model, best_params = gridsearch_model(
                            name, prep.X_train, prep.y_train
                        )
                        print(f"\nParameter Terbaik: {best_params}")
                        res = evaluasi_model(prep.y_test, best_model.predict(prep.X_test), name)
                        print(f"Akurasi: {res['accuracy'] * 100:.2f}%")
                        print(f"F1-score: {res['f1'] * 100:.2f}%")
                    else:
                        print(BOLD + RED + "Pilihan tidak valid." + RESET)
                except ValueError:
                    print(BOLD + RED + "Input harus angka." + RESET)

        elif pilihan == "21":
            cetak_subheader("21. Perbandingan Dataset (heart.csv vs heart1.csv)")
            print(YELLOW + "Membandingkan performa model pada kedua dataset..." + RESET)
            results = {}
            for ds in ["heart.csv", "heart1.csv"]:
                p = Preprocessor()
                p.load_data(ds)
                m = GaussianNB()
                m.fit(p.X_train, p.y_train)
                preds = m.predict(p.X_test)
                res = evaluasi_model(p.y_test, preds)
                results[ds] = res
                print(f"\n{ds}:")
                print(f"  Baris: {p.data_original.shape[0]}, Duplikat: {p.jumlah_duplikat_awal}")
                print(f"  Akurasi: {res['accuracy'] * 100:.2f}%, F1: {res['f1'] * 100:.2f}%")

            print("\n" + YELLOW + "Tabel Perbandingan:" + RESET)
            comp_df = compare_datasets(results)
            display(comp_df)

            print(YELLOW + "\n--- Benchmark heart1.csv ---" + RESET)
            p2 = Preprocessor()
            p2.load_data("heart1.csv")
            bench2, _ = benchmark_models(p2.X_train, p2.X_test, p2.y_train, p2.y_test)
            display(bench2)

        elif pilihan == "22":
            cetak_subheader("22. Simpan Model & Scaler")
            try:
                os.makedirs("models", exist_ok=True)
                with open("models/gaussian_nb_model.pkl", "wb") as f:
                    pickle.dump(model, f)
                with open("models/scaler.pkl", "wb") as f:
                    pickle.dump(prep.scaler, f)
                print(GREEN + "Model disimpan di 'models/gaussian_nb_model.pkl'" + RESET)
                print(GREEN + "Scaler disimpan di 'models/scaler.pkl'" + RESET)
            except Exception as e:
                print(BOLD + RED + f"Gagal: {e}" + RESET)

        elif pilihan == "0":
            print(BOLD + PINK + "★ Terima kasih CEO Adyatma86! Sampai jumpa. ★" + RESET)
            break

        else:
            print(BOLD + RED + "Pilihan tidak valid. Masukkan 0-22." + RESET)

        print(CYAN + "=" * 60 + RESET)
        input("\nTekan Enter untuk kembali ke menu...")


if __name__ == "__main__":
    main()
