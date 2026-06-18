import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB


def evaluasi_model(y_test, y_pred, model_name="Model"):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=False)
    return {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def kfold_evaluate(model_class, X, y, n_splits=5, **model_kwargs):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, precs, recs, f1s, cms = [], [], [], [], []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        clf = model_class(**model_kwargs)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        accs.append(accuracy_score(y_te, preds))
        precs.append(precision_score(y_te, preds, zero_division=0))
        recs.append(recall_score(y_te, preds, zero_division=0))
        f1s.append(f1_score(y_te, preds, zero_division=0))
        cms.append(confusion_matrix(y_te, preds))
    return {
        "accuracies": accs,
        "precisions": precs,
        "recalls": recs,
        "f1_scores": f1s,
        "confusion_matrices": cms,
        "mean_accuracy": np.mean(accs),
        "mean_precision": np.mean(precs),
        "mean_recall": np.mean(recs),
        "mean_f1": np.mean(f1s),
        "sum_cm": np.sum(cms, axis=0),
    }


def kfold_summary_table(kf_results):
    rows = []
    n = len(kf_results["accuracies"])
    for i in range(n):
        rows.append(
            {
                "Iterasi Validasi": f"Fold {i+1}",
                "Akurasi (%)": f"{kf_results['accuracies'][i]*100:.2f}",
                "Presisi (%)": f"{kf_results['precisions'][i]*100:.2f}",
                "Recall (%)": f"{kf_results['recalls'][i]*100:.2f}",
                "F1-Score (%)": f"{kf_results['f1_scores'][i]*100:.2f}",
            }
        )
    rows.append(
        {
            "Iterasi Validasi": "Rata-rata (Mean)",
            "Akurasi (%)": f"{kf_results['mean_accuracy']*100:.2f}",
            "Presisi (%)": f"{kf_results['mean_precision']*100:.2f}",
            "Recall (%)": f"{kf_results['mean_recall']*100:.2f}",
            "F1-Score (%)": f"{kf_results['mean_f1']*100:.2f}",
        }
    )
    return pd.DataFrame(rows)


def compute_roc_auc(model, X_test, y_test):
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)
    auc = roc_auc_score(y_test, y_proba)
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    return {"fpr": fpr, "tpr": tpr, "auc": auc, "thresholds": thresholds}


def benchmark_roc_auc(models_dict, X_test, y_test):
    results = {}
    for name, model in models_dict.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_proba)
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            results[name] = {"fpr": fpr, "tpr": tpr, "auc": auc}
    return results


def feature_importance_rf(X_train, y_train, feature_names):
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    return pd.DataFrame(
        {
            "Fitur": [feature_names[i] for i in indices],
            "Importance": importances[indices],
        }
    )


def select_k_best(X_train, y_train, X_test, feature_names, k=5):
    selector = SelectKBest(f_classif, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    selected_mask = selector.get_support()
    selected_features = [f for f, sel in zip(feature_names, selected_mask) if sel]
    return X_train_selected, X_test_selected, selected_features, selector


def rfe_selection(X_train, y_train, X_test, feature_names, n_features=5):
    estimator = RandomForestClassifier(random_state=42)
    selector = RFE(estimator, n_features_to_select=n_features)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    selected_features = [f for f, sel in zip(feature_names, selector.support_) if sel]
    return X_train_selected, X_test_selected, selected_features, selector


def compare_datasets(results_dict):
    rows = []
    for ds_name, metrics in results_dict.items():
        rows.append(
            {
                "Dataset": ds_name,
                "Akurasi (%)": f"{metrics['accuracy']*100:.2f}",
                "Presisi (%)": f"{metrics['precision']*100:.2f}",
                "Recall (%)": f"{metrics['recall']*100:.2f}",
                "F1-score (%)": f"{metrics['f1']*100:.2f}",
            }
        )
    return pd.DataFrame(rows)
