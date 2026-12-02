
from src.data_processing import (
    load_sample,
    validate_sample,
    prepare_labels,
    display_category_distribution
)


def test_load_sample():
    df = load_sample()

    assert len(df) == 800
    assert "choice_text" in df.columns


def test_validate_sample():
    df = load_sample()

    assert validate_sample(df) is True


def test_prepare_labels():
    df = load_sample()
    prepared_df = prepare_labels(df)

    assert prepared_df["deception_present"].isin([0, 1]).all()
    assert prepared_df["manipulation_present"].isin([0, 1]).all()


def test_category_distribution():
    df = load_sample()
    distribution = display_category_distribution(df)

    assert distribution.sum() == 800
    assert distribution["both"] == 200
    assert distribution["deception_only"] == 200
    assert distribution["manipulation_only"] == 200
    assert distribution["neither"] == 200
