"""Iris verisiyle KNN modelini eğit, değerlendir ve isteğe bağlı tahmin yap."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predict", nargs=4, type=float,
        metavar=("CANAK_UZUNLUGU", "CANAK_GENISLIGI", "TAC_UZUNLUGU", "TAC_GENISLIGI"),
        help="Santimetre cinsinden dört çiçek ölçüsü",
    )
    args = parser.parse_args()
    if args.predict is not None:
        measures = np.asarray(args.predict)
        if not np.isfinite(measures).all() or (measures <= 0).any():
            parser.error("Dört ölçü de pozitif ve sonlu olmalıdır.")

    iris = load_iris(as_frame=True)
    X, y = iris.data, iris.target
    names = iris.target_names.tolist()
    labels = list(range(len(names)))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    selection = GridSearchCV(
        pipeline,
        {"knn__n_neighbors": list(range(1, 16, 2))},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
    )
    selection.fit(X_train, y_train)
    predictions = selection.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    metrics = {
        "samples": len(X),
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "random_state": 42,
        "best_k": selection.best_params_["knn__n_neighbors"],
        "cv_accuracy": float(selection.best_score_),
        "test_accuracy": float(accuracy),
        "correct_predictions": int(np.trace(matrix)),
        "classification_report": classification_report(
            y_test, predictions, labels=labels, target_names=names,
            output_dict=True, zero_division=0,
        ),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    X.describe().T.to_csv(out / "feature_summary.csv", index_label="feature")
    y.map(dict(enumerate(names))).value_counts().sort_index().to_csv(
        out / "class_counts.csv", index_label="species"
    )
    pd.DataFrame(matrix, index=names, columns=names).to_csv(
        out / "confusion_matrix.csv", index_label="actual_species"
    )
    pd.DataFrame({
        "k": selection.cv_results_["param_knn__n_neighbors"],
        "mean_accuracy": selection.cv_results_["mean_test_score"],
        "std_accuracy": selection.cv_results_["std_test_score"],
    }).to_csv(out / "cross_validation.csv", index=False)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Seçilen k: {metrics['best_k']}")
    print(f"Eğitim çapraz doğrulama doğruluğu: {metrics['cv_accuracy']:.2%}")
    print(f"Test doğruluğu: {accuracy:.2%} ({np.trace(matrix)}/{len(y_test)})")
    if args.predict is not None:
        row = pd.DataFrame([args.predict], columns=X.columns)
        species = names[int(selection.predict(row)[0])]
        print(f"Tahmin: {species}")


if __name__ == "__main__":
    main()
