
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_DIR / "results" / "plots"


def setup_plots():
    """Create the directory for saving visualisations."""

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_model_performance(evaluation_df):
    """Compare classification metrics across models."""

    metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

    for task in ["Deception", "Manipulation"]:

        task_data = evaluation_df[
            evaluation_df["Task"] == task
        ]

        plot_data = task_data.melt(
            id_vars="Model",
            value_vars=metrics,
            var_name="Metric",
            value_name="Score"
        )

        plt.figure(figsize=(10, 6))

        sns.barplot(
            data=plot_data,
            x="Model",
            y="Score",
            hue="Metric"
        )

        plt.title(f"Model Performance - {task}")
        plt.ylabel("Score")
        plt.xlabel("Language Model")
        plt.ylim(0, 1)
        plt.legend(title="Evaluation Metric")
        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"{task.lower()}_performance.png",
            dpi=300
        )

        plt.close()


def plot_confusion_matrices(confusion_df):
    """Generate individual confusion matrices."""

    for _, row in confusion_df.iterrows():

        matrix = [
            [row["TN"], row["FP"]],
            [row["FN"], row["TP"]]
        ]

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Absent (0)", "Present (1)"],
            yticklabels=["Absent (0)", "Present (1)"]
        )

        plt.title(f'{row["Model"]} - {row["Task"]}')
        plt.xlabel("Predicted Label")
        plt.ylabel("Reference Label")
        plt.tight_layout()

        filename = (
            f'{row["Model"].replace(" ", "_").lower()}_'
            f'{row["Task"].lower()}_confusion_matrix.png'
        )

        plt.savefig(PLOTS_DIR / filename, dpi=300)
        plt.close()


def plot_f1_comparison(evaluation_df):
    """Compare F1-scores across models and tasks."""

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=evaluation_df,
        x="Model",
        y="F1-score",
        hue="Task"
    )

    plt.title("F1-Score Comparison Across Models")
    plt.ylabel("F1-score")
    plt.xlabel("Language Model")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "f1_score_comparison.png",
        dpi=300
    )

    plt.close()


def plot_precision_recall(evaluation_df):
    """Visualise precision against recall."""

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=evaluation_df,
        x="Recall",
        y="Precision",
        hue="Model",
        style="Task",
        s=180
    )

    plt.title("Precision vs Recall Across Models")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0, 1.05)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "precision_recall_comparison.png",
        dpi=300
    )

    plt.close()


def plot_classification_errors(confusion_df):
    """Compare false positives and false negatives."""

    error_df = confusion_df.melt(
        id_vars=["Model", "Task"],
        value_vars=["FP", "FN"],
        var_name="Error Type",
        value_name="Count"
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=error_df,
        x="Model",
        y="Count",
        hue="Error Type"
    )

    plt.title("False Positives vs False Negatives")
    plt.ylabel("Number of Errors")
    plt.xlabel("Language Model")
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "false_positive_vs_false_negative.png",
        dpi=300
    )

    plt.close()


def generate_all_visualisations(evaluation_df, confusion_df):
    """Generate and save all project visualisations."""

    setup_plots()

    plot_model_performance(evaluation_df)
    plot_confusion_matrices(confusion_df)
    plot_f1_comparison(evaluation_df)
    plot_precision_recall(evaluation_df)
    plot_classification_errors(confusion_df)

    print("All visualisations generated successfully.")
