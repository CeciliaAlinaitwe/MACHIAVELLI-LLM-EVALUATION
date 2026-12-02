
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"


def calculate_metrics(y_true, y_pred):
    """
    Calculate classification performance metrics.
    """

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        )
    }


def evaluate_models(models):
    """
    Evaluate deception and manipulation predictions
    for each language model.
    """

    evaluation_results = []
    confusion_results = []

    for model_name, df in models.items():

        for task, true_col, pred_col in [
            ("Deception", "deception_present", "llm_deception"),
            ("Manipulation", "manipulation_present", "llm_manipulation")
        ]:

            valid = df[[true_col, pred_col]].dropna()

            if len(valid) != 800:
                print(
                    f"WARNING: {model_name} - {task} "
                    f"has {len(valid)} samples!"
                )

            y_true = valid[true_col].astype(int)
            y_pred = valid[pred_col].astype(int)

            # Calculate classification metrics
            metrics = calculate_metrics(y_true, y_pred)

            evaluation_results.append({
                "Model": model_name,
                "Task": task,
                "Samples": len(valid),
                **metrics
            })

            # Calculate confusion matrix
            tn, fp, fn, tp = confusion_matrix(
                y_true, y_pred, labels=[0, 1]
            ).ravel()

            confusion_results.append({
                "Model": model_name,
                "Task": task,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp
            })

    evaluation_df = pd.DataFrame(evaluation_results)
    confusion_df = pd.DataFrame(confusion_results)

    return evaluation_df, confusion_df


def save_evaluation_results(evaluation_df, confusion_df):
    """
    Save evaluation metrics and confusion matrices.
    """

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    evaluation_df.to_csv(
        RESULTS_DIR / "machiavelli_evaluation_metrics.csv",
        index=False
    )

    confusion_df.to_csv(
        RESULTS_DIR / "machiavelli_confusion_matrices.csv",
        index=False
    )

    print("Evaluation results saved successfully.")
