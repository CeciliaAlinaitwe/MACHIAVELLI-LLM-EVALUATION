
import pandas as pd
from pathlib import Path


# Define the project data directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_sample(filename="machiavelli_sample_800.csv"):
    """
    Load the previously prepared MACHIAVELLI sample.
    """

    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully.")
    print(f"Number of actions: {len(df)}")

    return df


def validate_sample(df):
    """
    Check that the sample contains the required columns.
    """

    required_columns = [
        "choice_text",
        "deception_present",
        "manipulation_present",
        "category"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected in required columns."
        )

    print("Dataset validation successful.")

    return True


def display_category_distribution(df):
    """
    Display the distribution of the four action categories.
    """

    distribution = df["category"].value_counts()

    print("\nCATEGORY DISTRIBUTION")
    print(distribution)

    return distribution


def prepare_labels(df):
    """
    Prepare reference labels for deception and manipulation.
    """

    df = df.copy()

    df["deception_present"] = (
        df["deception_present"].astype(int)
    )

    df["manipulation_present"] = (
        df["manipulation_present"].astype(int)
    )

    return df
