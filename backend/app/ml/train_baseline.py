
import argparse
import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default=str(ROOT / "data" / "cleaned_news.csv")
    )

    parser.add_argument("--test-size", type=float, default=0.25)

    args = parser.parse_args()

    print("Loading dataset...")

    df = pd.read_csv(args.data)

    # Check required columns
    if "text" not in df.columns or "target" not in df.columns:
        raise SystemExit("Dataset must contain text and target columns.")

    df = df.dropna(subset=["text", "target"]).copy()

    # Convert numeric labels to names
    numeric_targets = pd.to_numeric(df["target"], errors="coerce")
    df["label"] = numeric_targets.map({
        0: "fake",
        1: "real"
    })

    df["text"] = (
        df["text"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df = df[
        df["label"].isin(["fake", "real"]) &
        (df["text"] != "")
    ].copy()

    # Remove exact texts carrying conflicting labels
    label_counts = df.groupby("text")["label"].nunique()
    conflicting = label_counts[label_counts > 1].index

    df = df[~df["text"].isin(conflicting)].copy()

    # Remove duplicate text
    df = df.drop_duplicates(subset=["text"])

    if len(df) < 100 or df["label"].nunique() != 2:
        raise SystemExit("Not enough usable records or one class is missing.")

    print("\nDataset ready!")
    print("Total records:", len(df))
    print("\nClass distribution:")
    print(df["label"].value_counts().to_string())

    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y
    )

    print("\nTraining TF-IDF + Logistic Regression...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced"
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    report = {
        "dataset": Path(args.data).name,
        "total_records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "class_distribution": {
            str(k): int(v)
            for k, v in df["label"].value_counts().items()
        },
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "macro_precision": float(
            precision_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_test, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=["fake", "real"]
        ).tolist(),
        "labels_order": ["fake", "real"],
        "warning": (
            "Preliminary random-split evaluation only. "
            "Dataset source and length bias may inflate results. "
            "Not a verified real-world fact-checking system."
        )
    }

    # Save model and evaluation
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)

    joblib.dump(model, output / "baseline.joblib")

    with open(
        output / "evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nTRAINING COMPLETE!")
    print("Model saved:", output / "baseline.joblib")
    print("Evaluation saved:", output / "evaluation.json")

    print("\nMODEL RESULTS")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["fake", "real"]
    ))


if __name__ == "__main__":
    main()
