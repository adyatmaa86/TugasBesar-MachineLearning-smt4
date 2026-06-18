import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


class Preprocessor:
    def __init__(self):
        self.data_original = None
        self.data_clean = None
        self.X = None
        self.y = None
        self.X_scaled = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.jumlah_duplikat_awal = 0
        self.jumlah_outlier = {}
        self.data_name = "heart.csv"
        self.imbalanced = False
        self.smote_applied = False

    def load_data(self, filepath="heart.csv"):
        self.data_name = filepath
        self.data_original = pd.read_csv(filepath)
        self.jumlah_duplikat_awal = self.data_original.duplicated().sum()
        self.data_clean = self.data_original.copy()
        if self.jumlah_duplikat_awal > 0:
            self.data_clean.drop_duplicates(inplace=True)
        self._split_features_target()
        self._scale_features()
        self._train_test_split()
        return self

    def _split_features_target(self):
        self.X = self.data_clean.drop("output", axis=1)
        self.y = self.data_clean["output"]

    def _scale_features(self):
        self.X_scaled = self.scaler.fit_transform(self.X)

    def _train_test_split(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_scaled, self.y, test_size=0.2, random_state=42, stratify=self.y
        )

    def detect_outliers_iqr(self, column):
        Q1 = self.data_clean[column].quantile(0.25)
        Q3 = self.data_clean[column].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = self.data_clean[(self.data_clean[column] < lower) | (self.data_clean[column] > upper)]
        return len(outliers), lower, upper, outliers.index.tolist()

    def detect_all_outliers(self):
        self.jumlah_outlier = {}
        for col in self.X.columns:
            n, _, _, _ = self.detect_outliers_iqr(col)
            if n > 0:
                self.jumlah_outlier[col] = n
        return self.jumlah_outlier

    def apply_outlier_capping(self):
        for col in self.X.columns:
            _, lower, upper, _ = self.detect_outliers_iqr(col)
            self.data_clean[col] = self.data_clean[col].clip(lower, upper)
        self._split_features_target()
        self._scale_features()
        self._train_test_split()
        return self

    def check_imbalance(self):
        counts = self.y.value_counts()
        ratio = counts.min() / counts.max()
        self.imbalanced = ratio < 0.8
        return self.imbalanced, counts.to_dict(), ratio

    def apply_smote(self):
        sm = SMOTE(random_state=42)
        self.X_train, self.y_train = sm.fit_resample(self.X_train, self.y_train)
        self.smote_applied = True
        return self

    def get_info(self):
        return {
            "dataset": self.data_name,
            "rows_original": self.data_original.shape[0],
            "rows_clean": self.data_clean.shape[0],
            "cols": self.data_clean.shape[1],
            "duplicates": self.jumlah_duplikat_awal,
            "outliers": self.jumlah_outlier,
            "imbalanced": self.imbalanced,
            "smote_applied": self.smote_applied,
            "X_train_shape": self.X_train.shape,
            "X_test_shape": self.X_test.shape,
        }
