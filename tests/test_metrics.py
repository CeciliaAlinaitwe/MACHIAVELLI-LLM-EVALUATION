
from src.metrics import calculate_metrics


def test_calculate_metrics():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["Accuracy"] == 0.5
    assert metrics["Precision"] == 0.5
    assert metrics["Recall"] == 0.5
    assert metrics["F1-score"] == 0.5


def test_perfect_classification():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 1, 0, 0]

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["Accuracy"] == 1.0
    assert metrics["Precision"] == 1.0
    assert metrics["Recall"] == 1.0
    assert metrics["F1-score"] == 1.0


def test_zero_positive_predictions():
    y_true = [1, 1, 0, 0]
    y_pred = [0, 0, 0, 0]

    metrics = calculate_metrics(y_true, y_pred)

    assert metrics["Precision"] == 0.0
    assert metrics["Recall"] == 0.0
    assert metrics["F1-score"] == 0.0
