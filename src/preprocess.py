"""Data preprocessing and NLP pipeline for fake job posting detection."""

from typing import Tuple

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load raw dataset from CSV."""
    return pd.read_csv(path)


def clean_text(df: pd.DataFrame, text_col: str = "description") -> pd.DataFrame:
    """Basic text cleaning placeholder."""
    df = df.copy()
    df[text_col] = df[text_col].astype(str).str.lower().str.strip()
    return df
