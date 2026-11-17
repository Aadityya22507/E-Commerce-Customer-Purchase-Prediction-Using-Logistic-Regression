"""ShopSmart E-Commerce Customer Purchase Prediction.

The original dataset and project objective are retained.  All learned
preprocessing steps are fitted only on the training partition.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from preprocessing import IQRClipper

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", palette="deep")

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Ecommerce_Purchase_Prediction_DataSet.csv"
PLOTS_DIR = BASE_DIR / "plots"
MODEL_DIR = BASE_DIR / "model"
PLOTS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Purchase"
ID_COLUMN = "Customer_ID"

# Same raw customer examples are used by the notebook and script.
SAMPLE_CUSTOMERS = pd.DataFrame({
    "Age": [25, 45, 32, 19],
    "Gender": ["Male", "Female", "Other", "Female"],
    "Device_Type": ["Mobile", "Desktop", "Mobile", "Tablet"],
    "Traffic_Source": ["Organic", "Email", "Social Media", "Paid Ads"],
    "Membership_Type": ["Regular", "Premium", "New", "New"],
    "Payment_Method": ["UPI", "Credit Card", "Wallet", "Cash on Delivery"],
    "Session_Duration_Min": [15.0, 4.5, 22.0, 8.0],
    "Pages_Viewed": [8, 3, 11, 5],
    "Products_Viewed": [5, 1, 7, 2],
    "Cart_Items": [3, 0, 4, 0],
    "Cart_Value_INR": [2500.0, 95.0, 3800.0, 500.0],
    "Discount_Percent": [10.5, 2.0, 18.0, 5.0],
    "Previous_Orders": [4, 0, 7, 1],
    "Days_Since_Last_Visit": [5.0, 90.0, 2.0, 30.0],
    "Email_Open_Rate": [0.65, 0.05, 0.85, 0.30],
    "Customer_Rating": [4.2, 2.1, 4.8, 3.0],
    "Returns_Last_Year": [1, 0, 2, 0],
})



def save_plot(filename: str):
    plt.savefig(PLOTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def build_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("outlier_treatment", IQRClipper(factor=1.5)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
        # StandardScaler is also fitted on training data for encoded columns.
        ("scaler", StandardScaler(with_mean=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ], remainder="drop", verbose_feature_names_out=False)


def make_eda(df: pd.DataFrame, numeric_columns, categorical_columns):
    """Create the original useful EDA charts with consistent filenames."""
    # 01 Target distribution
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["No Purchase (0)", "Purchase (1)"], counts.values,
                color=["#d97757", "#4c956c"], edgecolor="black")
    axes[0].set_title("Purchase Distribution - Count")
    axes[0].set_ylabel("Customers")
    for i, value in enumerate(counts.values):
        axes[0].text(i, value + max(counts.values) * .015, f"{value:,}", ha="center")
    axes[1].pie(counts.values, labels=["No Purchase", "Purchase"], autopct="%1.1f%%",
                colors=["#d97757", "#4c956c"], startangle=90)
    axes[1].set_title("Purchase Distribution - Percentage")
    fig.suptitle("Target Variable: Purchase")
    plt.tight_layout(); save_plot("01_target_distribution.png")

    # 02 Numerical distributions
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    for ax, col in zip(axes.flat, numeric_columns):
        sns.histplot(df[col].dropna(), bins=30, ax=ax, color="steelblue")
        ax.set_title(col)
    fig.suptitle("Numerical Feature Distributions")
    plt.tight_layout(); save_plot("02_numerical_distributions.png")

    # 03 Categorical distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, categorical_columns):
        counts_cat = df[col].fillna("Missing").value_counts()
        sns.barplot(x=counts_cat.index, y=counts_cat.values, ax=ax, color="steelblue")
        ax.set_title(col); ax.set_ylabel("Customers"); ax.tick_params(axis="x", rotation=30)
    axes.flat[-1].axis("off")
    fig.suptitle("Categorical Feature Distributions")
    plt.tight_layout(); save_plot("03_categorical_distributions.png")

    # 04 Purchase rate by category
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    overall = df[TARGET].mean() * 100
    for ax, col in zip(axes.flat, categorical_columns):
        rates = df.groupby(col, dropna=False)[TARGET].mean().mul(100).sort_values(ascending=False)
        labels = ["Missing" if pd.isna(x) else str(x) for x in rates.index]
        bars = ax.bar(labels, rates.values, color="steelblue", edgecolor="black")
        ax.axhline(overall, color="firebrick", linestyle="--", label=f"Overall {overall:.1f}%")
        ax.set_title(f"Purchase Rate by {col}"); ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=30); ax.legend(fontsize=8)
        for bar, value in zip(bars, rates.values):
            ax.text(bar.get_x()+bar.get_width()/2, value+1, f"{value:.1f}%", ha="center", fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Purchase Rate by Categorical Features")
    plt.tight_layout(); save_plot("04_purchase_rate_by_category.png")

    # 05 Correlation heatmap
    plt.figure(figsize=(13, 9))
    corr = df[numeric_columns + [TARGET]].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout(); save_plot("05_correlation_heatmap.png")

    # 06 Boxplots
    fig, axes = plt.subplots(4, 3, figsize=(15, 13))
    for ax, col in zip(axes.flat, numeric_columns):
        sns.boxplot(data=df, x=TARGET, y=col, ax=ax, color="lightsteelblue")
        ax.set_title(f"{col} by Purchase")
        ax.set_xticks([0, 1], labels=["No Purchase", "Purchase"])
    fig.suptitle("Numerical Features vs Purchase")
    plt.tight_layout(); save_plot("06_boxplots_vs_purchase.png")

    # 07 Missing values
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values()
    if len(missing):
        plt.figure(figsize=(10, 5))
        plt.barh(missing.index, missing.values / len(df) * 100, color="coral")
        plt.xlabel("Missing values (%)"); plt.title("Missing Value Percentage by Column")
        plt.tight_layout(); save_plot("07_missing_values.png")
    else:
        plt.figure(figsize=(8, 3)); plt.text(.5, .5, "No missing values", ha="center")
        plt.axis("off"); save_plot("07_missing_values.png")


def main():
    print("\nSHOPSMART - E-COMMERCE CUSTOMER PURCHASE PREDICTION")
    df = pd.read_csv(DATA_FILE)
    if len(df) != 10000:
        warnings.warn(f"PDF expects 10,000 records; dataset contains {len(df):,}.")
    if TARGET not in df:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")

    # EDA is descriptive only. No learned preprocessing is fitted here.
    model_df = df.drop(columns=[ID_COLUMN], errors="ignore").copy()
    numeric_columns = model_df.drop(columns=[TARGET]).select_dtypes(include=np.number).columns.tolist()
    categorical_columns = model_df.drop(columns=[TARGET]).select_dtypes(exclude=np.number).columns.tolist()
    make_eda(df, numeric_columns, categorical_columns)

    X = model_df.drop(columns=[TARGET])
    y = model_df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print(f"Train: {len(X_train):,}; Test: {len(X_test):,}")
    print("Preprocessing is fitted on training data only.")

    preprocessor = build_preprocessor(numeric_columns, categorical_columns)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    print("\nTEST SET RESULTS")
    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title():12s}: {value:.4f} ({value*100:.2f}%)")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["No Purchase", "Purchase"], zero_division=0))

    # 08 Coefficients from the fitted one-hot encoded model
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out().tolist()
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    coef_df = pd.DataFrame({"Feature": feature_names, "Coefficient": coefficients})
    coef_df = coef_df.reindex(coef_df.Coefficient.abs().sort_values(ascending=False).index)
    plot_coef = coef_df.head(25).sort_values("Coefficient")
    plt.figure(figsize=(10, 8))
    plt.barh(plot_coef.Feature, plot_coef.Coefficient,
             color=["#d97757" if v < 0 else "#4c956c" for v in plot_coef.Coefficient])
    plt.axvline(0, color="black", linewidth=.8)
    plt.xlabel("Coefficient (standardized feature scale)")
    plt.title("Logistic Regression - 25 Largest Absolute Coefficients")
    plt.tight_layout(); save_plot("08_feature_coefficients.png")

    # 09 Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["No Purchase", "Purchase"]).plot(
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title("Confusion Matrix")
    plt.tight_layout(); save_plot("09_confusion_matrix.png")

    # 10 ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {metrics['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC-AUC Curve"); plt.legend(loc="lower right")
    plt.tight_layout(); save_plot("10_roc_auc_curve.png")

    # Train/test comparison (same metrics and method)
    train_pred = pipeline.predict(X_train)
    train_prob = pipeline.predict_proba(X_train)[:, 1]
    train_metrics = {
        "Accuracy": accuracy_score(y_train, train_pred),
        "Precision": precision_score(y_train, train_pred, zero_division=0),
        "Recall": recall_score(y_train, train_pred, zero_division=0),
        "F1-Score": f1_score(y_train, train_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_train, train_prob),
    }
    test_metrics = {k: metrics[v] for k, v in [
        ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
        ("F1-Score", "f1_score"), ("ROC-AUC", "roc_auc")
    ]}
    comparison = pd.DataFrame({"Train": train_metrics, "Test": test_metrics})
    ax = comparison.plot(kind="bar", figsize=(9, 5), color=["#4c78a8", "#f58518"])
    ax.set_title("Train vs Test - Performance Comparison"); ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1); ax.tick_params(axis="x", rotation=0)
    for patch in ax.patches:
        ax.annotate(f"{patch.get_height():.3f}",
                    (patch.get_x()+patch.get_width()/2, patch.get_height()),
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout(); save_plot("11_train_vs_test.png")

    # 12 Metric dashboard
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
    for ax, (label, value) in zip(axes, test_metrics.items()):
        ax.bar([label], [value], color="steelblue")
        ax.set_ylim(0, 1); ax.set_title(f"{value:.3f}"); ax.tick_params(axis="x", labelrotation=25)
    fig.suptitle("Test Set Performance Metrics")
    plt.tight_layout(); save_plot("12_metrics_dashboard.png")

    # Sample customer predictions use the same raw categorical labels in both files.
    sample_predictions = SAMPLE_CUSTOMERS.copy()
    sample_predictions["Predicted_Purchase"] = pipeline.predict(SAMPLE_CUSTOMERS)
    sample_predictions["Purchase_Probability"] = pipeline.predict_proba(SAMPLE_CUSTOMERS)[:, 1]
    sample_predictions.to_csv(BASE_DIR / "sample_customer_predictions.csv", index=False)
    print("\nNEW CUSTOMER PREDICTIONS")
    print(sample_predictions[["Predicted_Purchase", "Purchase_Probability"]].to_string(index=False))

    # Persist complete pipeline plus separately accessible Logistic Regression model.
    joblib.dump(pipeline, MODEL_DIR / "purchase_prediction_pipeline.joblib")
    joblib.dump(pipeline.named_steps["classifier"], MODEL_DIR / "logistic_regression_model.joblib")
    joblib.dump(pipeline.named_steps["preprocessor"], MODEL_DIR / "preprocessing_pipeline.joblib")
    joblib.dump(X.columns.tolist(), MODEL_DIR / "feature_names.joblib")
    joblib.dump(feature_names, MODEL_DIR / "transformed_feature_names.joblib")
    metadata = {
        "project": "E-Commerce Customer Purchase Prediction",
        "company": "ShopSmart", "domain": "E-Commerce",
        "algorithm": "Logistic Regression", "target": TARGET,
        "target_classes": {"0": "No Purchase", "1": "Purchase"},
        "numeric_features": numeric_columns, "categorical_features": categorical_columns,
        "input_features": X.columns.tolist(), "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE, "metrics": metrics,
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (BASE_DIR / "evaluation_results.json").write_text(json.dumps({
        "test_metrics": metrics,
        "train_metrics": {k.lower().replace("-", "_"): float(v) for k, v in train_metrics.items()},
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }, indent=2), encoding="utf-8")

    # Dataset-derived EDA facts for the README and notebook.
    cat_purchase_rates = {}
    for col in categorical_columns:
        rates = df.groupby(col, dropna=False)[TARGET].mean().mul(100).sort_values(ascending=False)
        cat_purchase_rates[col] = {("Missing" if pd.isna(k) else str(k)): round(float(v), 2) for k, v in rates.items()}
    eda_summary = {
        "records": int(len(df)), "columns": int(df.shape[1]),
        "purchase_count": int((y == 1).sum()), "no_purchase_count": int((y == 0).sum()),
        "purchase_rate_percent": round(float(y.mean()*100), 2),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "purchase_rates_by_category": cat_purchase_rates,
        "numeric_purchase_means": df.groupby(TARGET)[numeric_columns].mean().round(2).to_dict(),
    }
    (BASE_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    print("\nSaved model pipeline, preprocessing, model, feature names and metadata.")
    print("All preprocessing estimators were fitted using X_train only.")
    print("Project run completed successfully.")


if __name__ == "__main__":
    main()
