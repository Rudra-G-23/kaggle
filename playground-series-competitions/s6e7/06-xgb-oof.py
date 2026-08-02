#!pip install rich  missingno  scikit-learn tqdm xgboost torch

import math
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import missingno as mnso
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from IPython.display import display
from pandas import DataFrame
from rich import print
from rich.pretty import pprint
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 100)
pd.set_option("display.max_rows", 20)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")

if torch.cuda.is_available():
    print("CUDA is available!")
    print(f"GPU Model: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA is NOT available. Check your Kaggle Accelerator settings.")

_categorical = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
]
_numerical = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]


class Config:
    # Competition
    SEASON: int = 6
    EPISODE: int = 7
    TEST_CODE: bool = True

    # Columns
    TARGET: str = "health_condition"
    CATEGORICAL_FEATURES: list[str] = _categorical
    NUMERICAL_FEATURES: list[str] = _numerical
    FEATURES: list[str] = _categorical + _numerical

    # Model Training
    N_FOLDS: int = 5
    STATE: int = 42
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # XGB model configuration
    # https://www.kaggle.com/code/mikhailnaumov/student-health-risk-xgb/notebook#Models
    XGB_MODEL_CONFIG: dict[str, int | float] = {
        "n_estimators": 50000,
        "learning_rate": 0.01,
        "random_state": 42,
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "enable_categorical": True,
        "device": DEVICE,
        "early_stopping_rounds": 100,
        "lambda": 2.627922614990343,
        "gamma": 2.46273187299254,
        "alpha": 3.32523674532134,
        "colsample_bytree": 0.22301862052512558,
        "subsample": 0.8787836708611473,
        "max_depth": 7,
        "min_child_weight": 8,
    }


class HelperFunc:
    @staticmethod
    def load_data(
        is_test: bool = Config.TEST_CODE,
    ) -> tuple[DataFrame, DataFrame, DataFrame]:
        """Help to load data in local and kaggle both environment."""
        is_kaggle = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

        if is_kaggle:
            base_path = f"/kaggle/input/competitions/playground-series-s{Config.SEASON}e{Config.EPISODE}"
        else:
            base_path = os.path.join(Path(__file__).resolve().parent, "data")

        train_df = pd.read_csv(os.path.join(base_path, "train.csv"))
        test_df = pd.read_csv(os.path.join(base_path, "test.csv"))
        sample_df = pd.read_csv(os.path.join(base_path, "sample_submission.csv"))

        summary = pd.DataFrame(
            {
                "Dataset": ["Train", "Test", "Sample Submission"],
                "Rows": [len(train_df), len(test_df), len(sample_df)],
                "Columns": [train_df.shape[1], test_df.shape[1], sample_df.shape[1]],
                "Memory (MB)": [
                    train_df.memory_usage(deep=True).sum() / 1024**2,
                    test_df.memory_usage(deep=True).sum() / 1024**2,
                    sample_df.memory_usage(deep=True).sum() / 1024**2,
                ],
            }
        )

        summary["Memory (MB)"] = summary["Memory (MB)"].round(1)
        display(summary)

        return sample_df, train_df, test_df

    @staticmethod
    def _plot_correlation(df: DataFrame) -> None:
        """Help to Plot correlation."""
        corr_matrix = df.select_dtypes(include=("int", "float")).corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        plt.figure(figsize=(10, 8))

        sns.heatmap(
            corr_matrix,
            mask=mask,
            cmap="coolwarm",
            vmax=1,
            vmin=-1,
            center=0,
            annot=True,
            fmt=".2f",
            square=True,
            linewidths=0.5,
        )

        plt.show()

    @staticmethod
    def _plot_pie_on_target(df: DataFrame) -> None:
        """Plot the target distribution as a pie chart."""
        df[Config.TARGET].value_counts().plot(kind="pie", autopct="%1.2f%%")
        plt.show()

    @staticmethod
    def _plot_univariate_distribution(df) -> None:
        df.select_dtypes(include=("int", "float")).hist(figsize=(20, 15))
        plt.show()

    @staticmethod
    def _plot_categorical_bivariate_distribution(df) -> None:
        num_features = len(Config.NUMERICAL_FEATURES)
        cols = 4
        rows = math.ceil(num_features / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 4))
        axes_flat = axes.flatten()

        for i, col in enumerate(Config.NUMERICAL_FEATURES):
            sns.boxplot(data=train_df, x=Config.TARGET, y=col, ax=axes_flat[i])
            axes_flat[i].set_title(col)

        for j in range(num_features, len(axes_flat)):
            fig.delaxes(axes_flat[j])

        plt.tight_layout()
        plt.show()

    @staticmethod
    def _plot_numerical_bivariate_analysis(df):
        num_plots = len(Config.CATEGORICAL_FEATURES)
        cols = 3
        rows = math.ceil(num_plots / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 5))
        axes_flat = axes.flatten()

        for i, col in enumerate(Config.CATEGORICAL_FEATURES):
            ax = axes_flat[i]
            num_unique = train_df[col].nunique()

            counts = train_df[col].value_counts()

            if num_unique <= 3:
                # Format as Pie Chart
                counts.plot(kind="pie", autopct="%.1f%%", ax=ax, startangle=90)
                ax.set_ylabel("")
            else:
                # Format as Bar Chart (Max 15 items)
                counts.plot(kind="bar", ax=ax, color="skyblue", edgecolor="black")
                ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
                ax.set_ylabel("Count")

            ax.set_title(
                f"{col} (Unique: {num_unique})", fontsize=12, fontweight="bold"
            )

        for j in range(num_plots, len(axes_flat)):
            fig.delaxes(axes_flat[j])

        plt.tight_layout()
        plt.show()

    def show_all_info(self, df: DataFrame, target=True) -> None:
        """Give all the information about the dataframe"""
        print(" --- HEAD ---")
        display(df.head(3))

        print("--- COLUMNS ---")
        pprint(df.columns.to_list())
        print("--- CATEGORICAL COLUMNS ---")
        pprint(df.select_dtypes(exclude=("int", "float")).columns.to_list())
        print("--- NUMERICAL COLUMNS ---")
        pprint(df.select_dtypes(include=("int", "float")).columns.to_list())

        print("--- INFO ---")
        pprint(df.info())

        print("--- DESCRIBE ---")
        display(df.describe(include="all").T)

        print("--- UNIQUE VALUE ---")
        pprint(df.nunique())

        print("--- NULL VALUE PCT ---")
        pprint(
            np.round(
                (df.isnull().sum() / len(df) * 100).sort_values(ascending=False), 2
            )
        )
        print("--- CHECK NULL VALUE RANDOMLY ---")
        mnso.matrix(df)
        plt.show()

        print("--- SKEWNESS ---")
        pprint(np.round(df.select_dtypes(include=("int", "float")).skew(), 2))
        self._plot_univariate_distribution(df)

        print("--- CORRELATION ---")
        self._plot_correlation(df)

        if target:
            print("--- TARGET ---")
            self._plot_pie_on_target(df)

        print("--- CATEGORICAL BIVARIATE ANALYSIS ---")
        self._plot_categorical_bivariate_distribution(df)

        print("--- NUMERICAL BIVARIATE ANALYSIS ---")
        self._plot_numerical_bivariate_analysis(df)


helper = HelperFunc()
sample_df, train_df, test_df = helper.load_data(is_test=Config.TEST_CODE)
# helper.show_all_info(train_df)


# Encoding Categorical Features
encoder = {}

for col in Config.CATEGORICAL_FEATURES:
    le = LabelEncoder()

    train_df[col] = le.fit_transform(train_df[col])
    encoder[col] = le

    test_df[col] = encoder[col].transform(test_df[col])

# Target encoding
target_le = LabelEncoder()
train_df[Config.TARGET] = target_le.fit_transform(train_df[Config.TARGET])


# Split
X = train_df.drop(["id", Config.TARGET], axis=1)
y = train_df[Config.TARGET]

X_test = test_df.drop("id", axis=1)

# https://www.kaggle.com/code/sofiagilka/s6e7-baseline-xgb
final_oof_preds = np.zeros((len(X), len(np.unique(y))))
test_preds_list = []
evals_results = []
models = []

if Config.TEST_CODE:
    skf = KFold(n_splits=Config.N_FOLDS, shuffle=True, random_state=Config.STATE)
else:
    skf = StratifiedKFold(
        n_splits=Config.N_FOLDS, shuffle=True, random_state=Config.STATE
    )

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"\n-*- Fold {fold + 1} -*-")

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # Re-apply balanced sample weights for the full training fold
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    model = XGBClassifier(**Config.XGB_MODEL_CONFIG)

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    models.append(model)  # Safely saving the model instance
    evals_results.append(model.evals_result())
    fold_preds = model.predict_proba(X_val)
    fold_ba = balanced_accuracy_score(y_val, np.argmax(fold_preds, axis=1))

    print(
        f"Best iteration: {model.best_iteration}, n_estimators configured: {model.n_estimators}"
    )
    print(f"Balanced Accuracy for fold {fold + 1}: {fold_ba:.5f}")

    final_oof_preds[val_idx] = fold_preds
    test_preds_list.append(model.predict_proba(X_test))

# Soft voting ensemble: averaging predicted probabilities across all cross-validation folds

test_preds = np.mean(test_preds_list, axis=0)
final_score = balanced_accuracy_score(y, np.argmax(final_oof_preds, axis=1))
print(f"\nFinal Balanced Accuracy of the ensemble on OOF: {final_score:.5f}")

# Prediction
test_preds = np.argmax(test_preds, axis=1)
inverse_test_preds = target_le.inverse_transform(test_preds)

# Submission
submission_df = pd.DataFrame({"id": test_df["id"], "class": inverse_test_preds})
submission_df.to_csv("submission.csv", index=False)
display(submission_df.head(3))
