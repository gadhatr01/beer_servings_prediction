import pandas as pd

from train_model import FEATURE_COLUMNS, TARGET_COLUMN, preprocess_data


def test_preprocess_data_returns_expected_shapes() -> None:
    df = pd.DataFrame(
        {
            "spirit_servings": [10, 20, None],
            "wine_servings": [5, None, 15],
            "total_litres_of_pure_alcohol": [1.0, 2.0, 3.0],
            "beer_servings": [100, 150, 200],
        }
    )

    X, y = preprocess_data(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert y.name == TARGET_COLUMN
    assert X.shape[0] == y.shape[0]
