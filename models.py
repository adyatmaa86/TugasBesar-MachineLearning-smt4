import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


BASE_MODELS = {
    "Gaussian Naive Bayes": GaussianNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(),
}

GRID_SEARCHES = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=42),
        "params": {
            "C": [0.01, 0.1, 1, 10, 100],
            "solver": ["lbfgs", "liblinear"],
        },
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7, None],
            "min_samples_split": [2, 5],
        },
    },
    "K-Nearest Neighbors": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
    },
}


def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        "model": model,
        "preds": preds,
        "accuracy": accuracy_score(y_test, preds) * 100,
        "precision": precision_score(y_test, preds, zero_division=0) * 100,
        "recall": recall_score(y_test, preds, zero_division=0) * 100,
        "f1": f1_score(y_test, preds, zero_division=0) * 100,
    }


def benchmark_models(X_train, X_test, y_train, y_test, models_dict=None):
    if models_dict is None:
        models_dict = BASE_MODELS
    results = []
    trained_models = {}
    for name, clf in models_dict.items():
        res = train_and_evaluate(clf, X_train, X_test, y_train, y_test)
        trained_models[name] = res["model"]
        results.append(
            {
                "Model": name,
                "Akurasi (%)": f"{res['accuracy']:.2f}",
                "Presisi (%)": f"{res['precision']:.2f}",
                "Recall (%)": f"{res['recall']:.2f}",
                "F1-score (%)": f"{res['f1']:.2f}",
            }
        )
    return pd.DataFrame(results), trained_models


def gridsearch_model(model_name, X_train, y_train, cv=5):
    if model_name not in GRID_SEARCHES:
        return None, None
    spec = GRID_SEARCHES[model_name]
    gs = GridSearchCV(
        spec["model"],
        spec["params"],
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_


def benchmark_with_tuning(X_train, X_test, y_train, y_test, cv_folds=5):
    results = []

    for name, clf in BASE_MODELS.items():
        res = train_and_evaluate(clf, X_train, X_test, y_train, y_test)
        results.append(
            {
                "Model": name,
                "Tuning": "Tidak",
                "Akurasi (%)": f"{res['accuracy']:.2f}",
                "Presisi (%)": f"{res['precision']:.2f}",
                "Recall (%)": f"{res['recall']:.2f}",
                "F1-score (%)": f"{res['f1']:.2f}",
            }
        )

    for model_name in GRID_SEARCHES:
        best_model, best_params = gridsearch_model(model_name, X_train, y_train, cv=cv_folds)
        if best_model is not None:
            res = train_and_evaluate(best_model, X_train, X_test, y_train, y_test)
            param_str = str(best_params)
            if len(param_str) > 40:
                param_str = param_str[:37] + "..."
            results.append(
                {
                    "Model": model_name + " (Tuned)",
                    "Tuning": param_str,
                    "Akurasi (%)": f"{res['accuracy']:.2f}",
                    "Presisi (%)": f"{res['precision']:.2f}",
                    "Recall (%)": f"{res['recall']:.2f}",
                    "F1-score (%)": f"{res['f1']:.2f}",
                }
            )

    return pd.DataFrame(results)
