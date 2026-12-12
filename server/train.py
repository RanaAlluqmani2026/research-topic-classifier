"""Train a title classifier and measure its performance on held-out records."""
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SERVER = Path(__file__).resolve().parent
UNCERTAIN_GAP = 0.15


def train():
    with (SERVER.parent / "data" / "titles.csv").open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    training, testing = train_test_split(
        records, test_size=0.25, random_state=42,
        stratify=[record["topic"] for record in records],
    )
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=3, max_iter=1000),
    )
    model.fit([row["title"] for row in training], [row["topic"] for row in training])
    titles = [row["title"] for row in testing]
    expected = [row["topic"] for row in testing]
    scores = model.predict_proba(titles)
    ordered = np.sort(scores, axis=1)
    gaps = ordered[:, -1] - ordered[:, -2]
    predicted = model.classes_[scores.argmax(axis=1)]
    matches = predicted == expected
    examples = {}
    for number, topic in enumerate(model.classes_, start=1):
        index = max(
            (i for i, label in enumerate(expected) if label == topic and matches[i]),
            key=lambda i: gaps[i],
        )
        examples[f"Example paper {number}"] = testing[index]
    examples["Ambiguous example"] = testing[int(gaps.argmin())]
    errors = [
        {**row, "predicted": str(guess), "margin": round(float(gap), 3)}
        for row, guess, gap, correct in zip(testing, predicted, gaps, matches)
        if not correct
    ]
    report = {
        "training_count": len(training),
        "test_count": len(testing),
        "accuracy": accuracy_score(expected, predicted),
        "label_order": model.classes_.tolist(),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=model.classes_).tolist(),
        "per_class": classification_report(expected, predicted, output_dict=True, zero_division=0),
        "low_margin_count": int((gaps < UNCERTAIN_GAP).sum()),
        "held_out_examples": examples,
        "example_errors": sorted(errors, key=lambda row: row["margin"], reverse=True)[:5],
    }
    (SERVER / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"model": model, "examples": examples}, SERVER / "classifier.joblib")
    print(f"Held-out accuracy: {report['accuracy']:.1%} on {len(testing)} titles")


if __name__ == "__main__":
    train()
