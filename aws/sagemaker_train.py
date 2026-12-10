"""
PropVal Analytics - SageMaker Training Entry Point
Trains the same HistGradientBoosting pipeline used by the local project.
"""

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"


def build_pipeline(seed: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "preprocessor",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=150,
                    learning_rate=0.08,
                    max_depth=8,
                    random_state=seed,
                ),
            ),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="hist_gb")
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    if args.model_name != "hist_gb":
        raise ValueError("This SageMaker training script supports hist_gb only.")

    train_dir = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))

    csv_files = sorted(train_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No training CSV found in {train_dir}")

    df = pd.concat(
        [pd.read_csv(file) for file in csv_files],
        ignore_index=True,
    )

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty or df[required].isnull().any().any():
        raise ValueError("Training data is empty or contains null values.")

    X_train = df[FEATURE_COLUMNS].copy()
    y_train = df[TARGET_COLUMN].copy()

    pipeline = build_pipeline(seed=args.seed)
    pipeline.fit(X_train, y_train)

    model_dir.mkdir(parents=True, exist_ok=True)
    output_file = model_dir / "model.joblib"
    joblib.dump(pipeline, output_file)

    print(f"Model family: HistGradientBoosting")
    print(f"Training rows: {len(X_train)}")
    print(f"Random seed: {args.seed}")
    print(f"Saved model: {output_file}")


if __name__ == "__main__":
    main()
