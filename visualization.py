import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "output_visualisasi"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def heatmap_korelasi(data, title="Heatmap Korelasi Fitur", filename="heatmap_korelasi.png"):
    plt.figure(figsize=(12, 10))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_confusion_matrix(cm, title="Matriks Kebingungan", filename="confusion_matrix.png",
                          labels=["Aktual 0", "Aktual 1"], pred_labels=["Prediksi 0", "Prediksi 1"]):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=pred_labels, yticklabels=labels)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Label Prediksi")
    plt.ylabel("Label Aktual")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_roc_curve(roc_results, title="Perbandingan Kurva ROC", filename="roc_curve.png"):
    plt.figure(figsize=(8, 6))
    for name, data in roc_results.items():
        plt.plot(data["fpr"], data["tpr"], lw=2,
                 label=f"{name} (AUC = {data['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Klasifikasi Acak")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Rasio Positif Palsu (FPR)", fontsize=12)
    plt.ylabel("Rasio Positif Sejati (TPR)", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_feature_importance(fi_df, title="Importansi Fitur (Random Forest)", filename="feature_importance.png"):
    plt.figure(figsize=(10, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(fi_df)))
    bars = plt.barh(range(len(fi_df)), fi_df["Importance"][::-1], color=colors[::-1])
    plt.yticks(range(len(fi_df)), fi_df["Fitur"][::-1])
    plt.xlabel("Importansi", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    for bar, val in zip(bars, fi_df["Importance"][::-1]):
        plt.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_distribusi_per_fitur(data, target_col="output", filename="distribusi_fitur.png"):
    features = data.drop(target_col, axis=1).columns
    n = len(features)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3.5))
    axes = axes.flatten()
    colors = {0: "#3498db", 1: "#e74c3c"}
    labels = {0: "Tidak Sakit", 1: "Sakit"}

    for i, feature in enumerate(features):
        for cls in [0, 1]:
            subset = data[data[target_col] == cls]
            axes[i].hist(subset[feature], bins=20, alpha=0.6,
                         color=colors[cls], label=labels[cls], density=True)
        axes[i].set_title(feature, fontsize=10, fontweight="bold")
        axes[i].legend(fontsize=8)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Distribusi Fitur per Kelas Target", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_boxplot_per_fitur(data, target_col="output", filename="boxplot_fitur.png"):
    features = data.drop(target_col, axis=1).columns
    n = len(features)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3.5))
    axes = axes.flatten()
    palette_colors = {0: "#3498db", 1: "#e74c3c"}
    label_map = {0: "Tidak Sakit", 1: "Sakit"}

    for i, feature in enumerate(features):
        sns.boxplot(x=target_col, y=feature, data=data, ax=axes[i],
                    hue=target_col, palette=palette_colors, legend=False)
        axes[i].set_title(feature, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_xticks([0, 1])
        axes[i].set_xticklabels([label_map[0], label_map[1]], fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Boxplot Fitur vs Kelas Target", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_pairplot(data, target_col="output", filename="pairplot.png"):
    sns.set_style("whitegrid")
    pairplot = sns.pairplot(
        data,
        hue=target_col,
        palette={0: "#3498db", 1: "#e74c3c"},
        diag_kind="kde",
        plot_kws={"alpha": 0.5, "s": 20},
    )
    pairplot.fig.suptitle("Pairplot Fitur-Fitur Penting", y=1.02, fontsize=14, fontweight="bold")
    path = os.path.join(OUTPUT_DIR, filename)
    pairplot.savefig(path, bbox_inches="tight", dpi=100)
    print(f"  Tersimpan: {path}")
    plt.show()


def plot_eda_report(data, target_col="output"):
    print("  Menghasilkan visualisasi EDA...")
    heatmap_korelasi(data, filename="1_heatmap_korelasi.png")
    plot_distribusi_per_fitur(data, target_col, filename="2_distribusi_fitur.png")
    plot_boxplot_per_fitur(data, target_col, filename="3_boxplot_fitur.png")
    print("  EDA selesai! Semua grafik tersimpan di folder 'output_visualisasi/'")
