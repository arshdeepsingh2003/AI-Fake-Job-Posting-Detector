"""Unit tests for preprocessing pipeline."""

import pandas as pd

from src.preprocess import clean_text


def test_clean_text_converts_to_lowercase():
    df = pd.DataFrame({"description": ["Hello WORLD"]})
    out = clean_text(df)
    assert out.loc[0, "description"] == "hello world"
