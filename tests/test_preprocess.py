import pandas as pd
import pytest

from src.data.preprocess import (
    remove_duplicates,
    remove_empty_rows
)

def test_remove_duplicates():
    dataframe = pd.DataFrame({
        "game": ["A", "A", "B"]
    })

    result = remove_duplicates(dataframe)

    assert result["game"].tolist() == ["A", "B"]

def test_remove_empty_rows():
    dataframe = pd.DataFrame({
        "game": ["A", None, "B"]
    })

    result = remove_empty_rows(
        dataframe,
        ["game"]
    )

    assert result["game"].tolist() == ["A", "B"]

def test_remove_empty_rows_invalid_column():
    dataframe = pd.DataFrame({
        "game": ["A"]
    })

    with pytest.raises(ValueError):
        remove_empty_rows(
            dataframe,
            ["user_id"]
        )