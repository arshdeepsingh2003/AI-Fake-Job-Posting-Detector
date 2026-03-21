"""Data preprocessing and NLP pipeline for fake job posting detection."""

"""
src/preprocess.py
=================
Data loading, cleaning, and NLP preprocessing pipeline.

This module handles:
  - Loading the raw Kaggle dataset
  - Handling missing values
  - Combining text features into a single corpus column
  - NLP preprocessing: lowercasing, punctuation removal,
    tokenization, stopword removal, and stemming/lemmatization
  - Train/test splitting
  - TF-IDF vectorization

Usage:
    from src.preprocess import load_data, preprocess_text, prepare_features
"""

import re
import string
import logging
import pandas as pd
import numpy as np
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── NLTK downloads (run once) ──────────────────────────────────────────────────
def download_nltk_resources() -> None:
    """Download required NLTK datasets if not already present."""
    resources = ["stopwords", "punkt", "wordnet", "omw-1.4", "punkt_tab"]
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            logger.warning(f"Could not download NLTK resource '{resource}': {e}")

download_nltk_resources()

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


# ── 1. Data Loading ────────────────────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw Kaggle dataset from a CSV file.

    Args:
        filepath: Path to 'fake_job_postings.csv'

    Returns:
        Raw DataFrame with all original columns.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Download from: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction\n"
            "and place it in data/raw/"
        )

    df = pd.read_csv(filepath)
    logger.info(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    logger.info(f"Fraudulent postings: {df['fraudulent'].sum():,} "
                f"({df['fraudulent'].mean() * 100:.1f}%)")
    return df


# ── 2. Missing Value Handling ──────────────────────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values in text columns with empty strings and
    drop rows missing the target label.

    Args:
        df: Raw DataFrame

    Returns:
        Cleaned DataFrame
    """
    text_columns = [
        "title", "location", "department", "company_profile",
        "description", "requirements", "benefits",
        "employment_type", "required_experience",
        "required_education", "industry", "function",
    ]

    # Fill missing text fields with empty string
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("")

    # Drop rows where target is missing
    before = len(df)
    df = df.dropna(subset=["fraudulent"])
    after = len(df)
    if before != after:
        logger.warning(f"Dropped {before - after} rows with missing target label.")

    logger.info(f"After cleaning: {df.shape[0]:,} rows remain")
    return df.reset_index(drop=True)


# ── 3. Feature Combination ─────────────────────────────────────────────────────
def combine_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate all relevant text columns into a single 'text_combined'
    feature. This gives the TF-IDF vectorizer rich signal.

    Columns combined:
        title + company_profile + description + requirements + benefits

    Args:
        df: Cleaned DataFrame

    Returns:
        DataFrame with new 'text_combined' column
    """
    df["text_combined"] = (
        df["title"].str.strip() + " "
        + df["company_profile"].str.strip() + " "
        + df["description"].str.strip() + " "
        + df["requirements"].str.strip() + " "
        + df["benefits"].str.strip()
    )
    logger.info("Created 'text_combined' column from 5 text fields.")
    return df


# ── 4. NLP Text Preprocessing ─────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """
    Apply full NLP preprocessing pipeline to a single string.

    Pipeline:
        1. Lowercase
        2. Remove URLs
        3. Remove HTML tags
        4. Remove punctuation and digits
        5. Tokenize
        6. Remove stopwords
        7. Lemmatize tokens

    Args:
        text: Raw input string

    Returns:
        Cleaned, space-joined token string
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # 4. Remove punctuation and digits
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)

    # 5. Tokenize
    tokens = word_tokenize(text)

    # 6. Remove stopwords + short tokens
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    # 7. Lemmatize
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def apply_text_preprocessing(df: pd.DataFrame,
                              column: str = "text_combined") -> pd.DataFrame:
    """
    Apply preprocess_text() to an entire DataFrame column with a progress log.

    Args:
        df: DataFrame containing the column
        column: Name of the text column to process

    Returns:
        DataFrame with new 'text_clean' column
    """
    logger.info(f"Preprocessing text in column '{column}' ...")
    df["text_clean"] = df[column].apply(preprocess_text)
    logger.info("Text preprocessing complete.")
    return df


# ── 5. Metadata Feature Engineering ───────────────────────────────────────────
def engineer_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional numeric/boolean features from metadata fields.

    New features:
        - has_salary_range     : 1 if salary_range is non-empty
        - has_company_logo     : 1 if company logo is present
        - has_questions        : 1 if screening questions exist
        - description_length   : character count of job description
        - requirements_length  : character count of requirements
        - title_length         : word count in job title
        - telecommuting        : pass-through boolean

    Args:
        df: DataFrame after text combination

    Returns:
        DataFrame with additional metadata feature columns
    """
    df["has_salary_range"] = (df["salary_range"].fillna("") != "").astype(int)
    df["has_company_logo"] = df["has_company_logo"].fillna(0).astype(int)
    df["has_questions"] = df["has_questions"].fillna(0).astype(int)
    df["description_length"] = df["description"].str.len()
    df["requirements_length"] = df["requirements"].str.len()
    df["title_word_count"] = df["title"].str.split().str.len()
    df["telecommuting"] = df["telecommuting"].fillna(0).astype(int)

    logger.info("Engineered 7 metadata features.")
    return df


# ── 6. Train/Test Split ────────────────────────────────────────────────────────
def split_data(df: pd.DataFrame,
               test_size: float = 0.20,
               random_state: int = 42):
    """
    Stratified train/test split to preserve class imbalance ratio.

    Args:
        df: Fully preprocessed DataFrame
        test_size: Fraction of data for testing (default 0.20)
        random_state: Reproducibility seed

    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
               where X contains both text and metadata features.
    """
    X = df[["text_clean",
            "has_salary_range", "has_company_logo", "has_questions",
            "description_length", "requirements_length",
            "title_word_count", "telecommuting"]]
    y = df["fraudulent"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    logger.info(f"Train size : {len(X_train):,} samples "
                f"(fraud: {y_train.sum():,})")
    logger.info(f"Test size  : {len(X_test):,} samples "
                f"(fraud: {y_test.sum():,})")
    return X_train, X_test, y_train, y_test


# ── 7. TF-IDF Vectorization ────────────────────────────────────────────────────
def build_tfidf_matrix(X_train: pd.DataFrame,
                        X_test: pd.DataFrame,
                        max_features: int = 10_000,
                        ngram_range: tuple = (1, 2)):
    """
    Fit TF-IDF on training text and transform both train and test sets.
    Concatenate TF-IDF features with numeric metadata features.

    Args:
        X_train: Training feature DataFrame
        X_test: Test feature DataFrame
        max_features: Vocabulary size cap (default 10,000)
        ngram_range: Unigrams + bigrams by default

    Returns:
        Tuple: (X_train_final, X_test_final, tfidf_vectorizer)
    """
    metadata_cols = [
        "has_salary_range", "has_company_logo", "has_questions",
        "description_length", "requirements_length",
        "title_word_count", "telecommuting",
    ]

    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,          # Apply log normalization to TF
        min_df=3,                   # Ignore very rare terms
        max_df=0.90,                # Ignore overly common terms
        strip_accents="unicode",
        analyzer="word",
    )

    logger.info(f"Fitting TF-IDF (max_features={max_features}, "
                f"ngram_range={ngram_range}) ...")

    X_train_tfidf = tfidf.fit_transform(X_train["text_clean"])
    X_test_tfidf  = tfidf.transform(X_test["text_clean"])

    # Convert metadata to sparse and concatenate horizontally
    X_train_meta = csr_matrix(X_train[metadata_cols].values)
    X_test_meta  = csr_matrix(X_test[metadata_cols].values)

    X_train_final = hstack([X_train_tfidf, X_train_meta])
    X_test_final  = hstack([X_test_tfidf,  X_test_meta])

    logger.info(f"Final feature matrix shape (train): {X_train_final.shape}")
    logger.info(f"Final feature matrix shape (test) : {X_test_final.shape}")

    return X_train_final, X_test_final, tfidf


# ── 8. Full Pipeline Runner ────────────────────────────────────────────────────
def run_preprocessing_pipeline(raw_filepath: str,
                                processed_dir: str = "data/processed"):
    """
    End-to-end preprocessing pipeline.

    Steps:
        1. Load raw CSV
        2. Handle missing values
        3. Engineer metadata features
        4. Combine text columns
        5. Apply NLP preprocessing
        6. Split into train/test sets
        7. Build TF-IDF + metadata matrices

    Args:
        raw_filepath: Path to raw CSV file
        processed_dir: Directory to save intermediate artifacts

    Returns:
        Dict with keys:
            X_train, X_test, y_train, y_test, tfidf, df_clean
    """
    df = load_data(raw_filepath)
    df = handle_missing_values(df)
    df = engineer_metadata_features(df)
    df = combine_text_features(df)
    df = apply_text_preprocessing(df)

    # Save cleaned DataFrame
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    clean_path = Path(processed_dir) / "cleaned_data.csv"
    df.to_csv(clean_path, index=False)
    logger.info(f"Cleaned data saved → {clean_path}")

    X_train, X_test, y_train, y_test = split_data(df)
    X_train_final, X_test_final, tfidf = build_tfidf_matrix(X_train, X_test)

    return {
        "X_train": X_train_final,
        "X_test":  X_test_final,
        "y_train": y_train,
        "y_test":  y_test,
        "tfidf":   tfidf,
        "df_clean": df,
        "X_train_raw": X_train,
        "X_test_raw":  X_test,
    }


if __name__ == "__main__":
    results = run_preprocessing_pipeline("data/raw/fake_job_postings.csv")
    print("\nPreprocessing complete. Keys:", list(results.keys()))