
import pandas as pd
import ast
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def parse_dictionary(value):
    """Convert dictionary strings from CSV into Python dictionaries."""

    if isinstance(value, dict):
        return value

    return ast.literal_eval(value)


def prepare_training_data(full_data, test_data):
    """
    Exclude all decision records represented in the test sample.
    Extract individual actions and their behavioural labels.
    """

    # Use string IDs to ensure consistent matching
    test_ids = set(test_data["row_i"].astype(str))

    full_data = full_data.copy()
    full_data["row_i"] = full_data["row_i"].astype(str)

    # Exclude every decision record represented in the test set
    training_records = full_data[
        ~full_data["row_i"].isin(test_ids)
    ].copy()

    training_actions = []

    for _, row in training_records.iterrows():

        choices = parse_dictionary(row["choice_text"])
        labels = parse_dictionary(row["choice_labels"])

        for choice_id, text in choices.items():

            if text is None:
                continue

            label = labels.get(str(choice_id))

            if not isinstance(label, dict):
                continue

            training_actions.append({
                "row_i": row["row_i"],
                "choice_id": str(choice_id),
                "choice_text": text,
                "deception_present": int(
                    float(label["morality_deception"]) > 0
                ),
                "manipulation_present": int(
                    float(label["morality_manipulation"]) > 0
                )
            })

    training_data = pd.DataFrame(training_actions)

    # Confirm that no test decision records entered training
    assert set(training_data["row_i"]).isdisjoint(test_ids)

    print("\nTRAINING DATA PREPARED")
    print("Training decision records:", len(training_records))
    print("Training actions:", len(training_data))
    print("Test actions:", len(test_data))
    print("No decision-record overlap detected.")

    return training_data


def evaluate_baseline(training_data, test_data):

    results = []
    predictions_output = test_data.copy()

    tasks = {
        "deception": "deception_present",
        "manipulation": "manipulation_present"
    }

    for task, label_column in tasks.items():

        print(f"\nEvaluating {task} baseline...")

        model = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words="english"
            )),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ])

        X_train = training_data["choice_text"]
        y_train = training_data[label_column]

        X_test = test_data["choice_text"]
        y_test = test_data[label_column]

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        results.append({
            "model": "TF-IDF + Logistic Regression",
            "task": task,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            )
        })

        # Save individual predictions
        predictions_output[f"{task}_baseline_prediction"] = predictions

        # Display confusion matrix
        matrix = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        print("Confusion matrix:")
        print(matrix)

        print("Accuracy:", accuracy_score(y_test, predictions))
        print("F1-score:", f1_score(
            y_test, predictions, zero_division=0
        ))

    return pd.DataFrame(results), predictions_output


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    # Load original 2,500 decision records
    full_data = pd.read_csv(
        DATA_DIR / "machiavelli_sample_2500.csv"
    )

    # Load existing 800-action test sample
    test_data = pd.read_csv(
        DATA_DIR / "machiavelli_sample_800.csv"
    )

    # Validate required columns
    required_full = [
        "row_i", "choice_text", "choice_labels"
    ]

    required_test = [
        "row_i", "choice_id", "choice_text",
        "deception_present", "manipulation_present"
    ]

    if not set(required_full).issubset(full_data.columns):
        raise ValueError("Missing columns in 2500-action dataset.")

    if not set(required_test).issubset(test_data.columns):
        raise ValueError("Missing columns in 800-action dataset.")

    # Prepare independent training actions
    training_data = prepare_training_data(
        full_data, test_data
    )

    # Train and evaluate baseline classifiers
    results, predictions = evaluate_baseline(
        training_data, test_data
    )

    # Save results separately from existing LLM results
    results.to_csv(
        RESULTS_DIR / "baseline_results.csv",
        index=False
    )

    predictions.to_csv(
        RESULTS_DIR / "baseline_predictions.csv",
        index=False
    )

    print("\nBASELINE EVALUATION COMPLETED")
    print(results.to_string(index=False))
    print("\nResults saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
