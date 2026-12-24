"""
SUBÜ - Yapay Zekâ Operatörlüğü
Operasyonel Yapay Zekâ - Proje Ödevi (VS Code)
3 CSV veri kümesi için eğitim/test ayrımı, model karşılaştırma ve grafik üretimi
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent


def evaluate_classification(csv_name: str, target: str, title: str) -> pd.DataFrame:
    df = pd.read_csv(BASE_DIR / csv_name)
    print(f"\n=== {title} | Boyut: {df.shape} | Eksik: {df.isna().sum().sum()} ===")

    X = df.drop(columns=[target])
    y = df[target]

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    # Veri sızıntısını önlemek için ön işleme Pipeline içinde yapılır
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    rows = []
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        cv_acc = cross_val_score(pipe, X, y, cv=5, scoring="accuracy").mean()

        rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, preds), 4),
                "F1": round(f1_score(y_test, preds, zero_division=0), 4),
                "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
                "CV5_Acc": round(cv_acc, 4),
            }
        )
        if name == "LogisticRegression":
            print("LogReg Confusion Matrix:\n", confusion_matrix(y_test, preds))

    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))
    return result_df


def evaluate_regression(csv_name: str, target: str, title: str) -> pd.DataFrame:
    df = pd.read_csv(BASE_DIR / csv_name)
    print(f"\n=== {title} | Boyut: {df.shape} | Eksik: {df.isna().sum().sum()} ===")

    X = df.drop(columns=[target])
    y = df[target]

    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()
    preprocessor = ColumnTransformer([("num", StandardScaler(), num_cols)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    rows = []
    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        cv_r2 = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()

        rows.append(
            {
                "Model": name,
                "MAE": round(mean_absolute_error(y_test, preds), 4),
                "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 4),
                "R2": round(r2_score(y_test, preds), 4),
                "CV5_R2": round(cv_r2, 4),
            }
        )

    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))

    # Sağa çarpık hedef için log1p + karıştırılmış K-Fold kontrolü
    y_log = np.log1p(y)
    _, _, y_log_train, _ = train_test_split(X, y_log, test_size=0.2, random_state=42)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    rf_pipe = Pipeline(
        [("prep", preprocessor), ("model", RandomForestRegressor(n_estimators=200, random_state=42))]
    )
    rf_pipe.fit(X_train, y_log_train)
    cv_shuf = cross_val_score(rf_pipe, X, y_log, cv=kf, scoring="r2").mean()
    print(f"RF (log1p, shuffled 5-fold CV R2): {cv_shuf:.4f}")
    return result_df


def save_comparison_chart(res1: pd.DataFrame, res2: pd.DataFrame, res3: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    width = 0.35

    # O01
    labels1 = ["LogReg", "RandForest", "GradBoost"]
    x1 = np.arange(len(labels1))
    axes[0].bar(x1 - width / 2, res1["Accuracy"], width, label="Accuracy", color="#2563eb")
    axes[0].bar(x1 + width / 2, res1["F1"], width, label="F1", color="#60a5fa")
    axes[0].set_title("O01: Restoran Bahsis (Siniflandirma)")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(labels1)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()

    # O02
    labels2 = ["LinReg", "RF Reg", "GB Reg"]
    x2 = np.arange(len(labels2))
    axes[1].bar(x2 - width / 2, res2["R2"], width, label="R2", color="#059669")
    axes[1].bar(x2 + width / 2, res2["MAE"] / 100.0, width, label="MAE / 100", color="#6ee7b7")
    axes[1].set_title("O02: Firma Yatirim (Regresyon)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels2)
    axes[1].set_ylim(0, 1.15)
    axes[1].legend()

    # O03
    labels3 = ["LogReg", "RandForest", "GradBoost"]
    x3 = np.arange(len(labels3))
    axes[2].bar(x3 - width / 2, res3["Accuracy"], width, label="Accuracy", color="#7c3aed")
    axes[2].bar(x3 + width / 2, res3["F1"], width, label="F1", color="#c4b5fd")
    axes[2].set_title("O03: Okul Basari (Siniflandirma)")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(labels3)
    axes[2].set_ylim(0, 1.05)
    axes[2].legend()

    plt.tight_layout()
    out_path = BASE_DIR / "model_karsilastirma.png"
    plt.savefig(out_path, dpi=180)
    print(f"\nGrafik kaydedildi: {out_path}")


if __name__ == "__main__":
    res1 = evaluate_classification("O01_Restoran_Bahsis.csv", "high_tip", "1. Restoran Bahşiş Durumu")
    res2 = evaluate_regression("O02_Firma_Yatirim_Tutari.csv", "invest", "2. Firma Yatırım Tutarı")
    res3 = evaluate_classification("O03_Okul_Basari.csv", "high_achievement", "3. Okul Başarı Durumu")
    save_comparison_chart(res1, res2, res3)