from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/drinks.csv"
DATA_PATH = Path("data/drinks.csv")
EDA_FIGURE_PATH = Path("eda_summary.png")
MODEL_PATH = Path("best_model.joblib")
SCALER_PATH = Path("scaler.joblib")
METRICS_PATH = Path("model_metrics.json")

FEATURE_COLUMNS = ["spirit_servings", "wine_servings", "total_litres_of_pure_alcohol"]
TARGET_COLUMN = "beer_servings"


def load_dataset() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    df = pd.read_csv(DATA_URL)
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def exploratory_data_analysis(df: pd.DataFrame) -> None:
    print("\nDataset shape:", df.shape)
    print("\nMissing values:\n", df.isna().sum())
    print("\nSample rows:\n", df[["country", *FEATURE_COLUMNS, TARGET_COLUMN]].head())
    print("\nSummary statistics:\n", df[[*FEATURE_COLUMNS, TARGET_COLUMN]].describe())

    corr = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(EDA_FIGURE_PATH)
    plt.close()


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = df[[*FEATURE_COLUMNS, TARGET_COLUMN]].copy()
    data = data.dropna(subset=[TARGET_COLUMN])
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    return X, y


def build_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def train_and_evaluate() -> dict[str, dict[str, float]]:
    df = load_dataset()
    exploratory_data_analysis(df)
    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=200),
    }

    results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, object] = {}
    for name, model in models.items():
        model.fit(X_train_processed, y_train)
        predictions = model.predict(X_test_processed)
        mse = mean_squared_error(y_test, predictions)
        results[name] = {
            "mae": mean_absolute_error(y_test, predictions),
            "mse": mse,
            "rmse": mse ** 0.5,
            "r2": r2_score(y_test, predictions),
        }
        fitted_models[name] = model

    best_model_name = min(results, key=lambda name: results[name]["rmse"])
    best_model = fitted_models[best_model_name]

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(preprocessor, SCALER_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\nModel results:")
    for name, metrics in results.items():
        print(f"{name}: {metrics}")
    print(f"\nBest model: {best_model_name}")
    return results


if __name__ == "__main__":
    train_and_evaluate()
