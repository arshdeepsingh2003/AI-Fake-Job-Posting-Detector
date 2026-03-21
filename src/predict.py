"""
src/predict.py
==============
Prediction interface for the trained Fake Job Detector.

This module provides:
  - predict_single()  : Predict one job posting from a text string
  - predict_batch()   : Predict from a list of job posting dicts
  - load_predictor()  : Load model artifacts and return a Predictor object

CLI Usage:
    python src/predict.py --title "Data Scientist" \
                          --description "We are hiring..." \
                          --requirements "Python, ML experience"

Programmatic Usage:
    from src.predict import load_predictor
    predictor = load_predictor("logistic_regression")
    result = predictor.predict_single("Amazing job! Send us your bank details.")
"""

import argparse
import logging
import json
from pathlib import Path
from typing import Union

import joblib
from scipy.sparse import hstack, csr_matrix
import numpy as np

from src.preprocess import preprocess_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Metadata defaults (used when metadata is not provided) ──────────────────
_META_DEFAULTS = {
    "has_salary_range": 0,
    "has_company_logo": 0,
    "has_questions":    0,
    "description_length": 0,
    "requirements_length": 0,
    "title_word_count": 0,
    "telecommuting":    0,
}

_METADATA_COLS = list(_META_DEFAULTS.keys())

# Confidence thresholds for human-readable verdict
_THRESHOLDS = {
    "VERY HIGH RISK": 0.85,
    "HIGH RISK":      0.65,
    "MODERATE RISK":  0.45,
    "LOW RISK":       0.25,
    "VERY LOW RISK":  0.0,
}


class JobPostingPredictor:
    """
    Encapsulates the trained model + TF-IDF vectorizer for easy inference.

    Attributes:
        model: Fitted sklearn estimator
        tfidf: Fitted TfidfVectorizer
        model_name: Display name
    """

    def __init__(self, model, tfidf, model_name: str = "Model"):
        self.model      = model
        self.tfidf      = tfidf
        self.model_name = model_name

    # ── Single Prediction ──────────────────────────────────────────────────
    def predict_single(self,
                        title: str = "",
                        description: str = "",
                        requirements: str = "",
                        company_profile: str = "",
                        benefits: str = "",
                        metadata: dict = None) -> dict:
        """
        Predict whether a single job posting is fraudulent.

        Args:
            title:           Job title text
            description:     Full job description
            requirements:    Required skills/experience
            company_profile: About the company
            benefits:        Listed benefits
            metadata:        Dict with any of the _META_DEFAULTS keys

        Returns:
            Dict with:
                - label          : "FAKE" or "REAL"
                - confidence     : Probability of being fake (0–1)
                - risk_level     : Human-readable risk tier
                - clean_text     : Preprocessed input (for debugging)
                - model          : Name of model used
        """
        # Combine text fields (mirrors training logic)
        raw_text = " ".join([title, company_profile, description,
                              requirements, benefits])
        clean    = preprocess_text(raw_text)

        # TF-IDF transform
        tfidf_vec = self.tfidf.transform([clean])

        # Metadata features
        meta = dict(_META_DEFAULTS)
        if metadata:
            for k, v in metadata.items():
                if k in meta:
                    meta[k] = v

        # Derive metadata from text if not supplied
        if not metadata:
            meta["description_length"]  = len(description)
            meta["requirements_length"] = len(requirements)
            meta["title_word_count"]    = len(title.split())

        meta_vec = csr_matrix([[meta[c] for c in _METADATA_COLS]])

        # Combine and predict
        X = hstack([tfidf_vec, meta_vec])
        pred = self.model.predict(X)[0]
        prob = (
            self.model.predict_proba(X)[0][1]
            if hasattr(self.model, "predict_proba") else None
        )

        risk = self._get_risk_level(prob) if prob is not None else "UNKNOWN"

        return {
            "label":      "FAKE" if pred == 1 else "REAL",
            "confidence": round(float(prob), 4) if prob is not None else None,
            "risk_level": risk,
            "clean_text": clean[:200] + "..." if len(clean) > 200 else clean,
            "model":      self.model_name,
        }

    # ── Batch Prediction ───────────────────────────────────────────────────
    def predict_batch(self, postings: list) -> list:
        """
        Predict on a list of job posting dictionaries.

        Each dict should have keys: title, description, requirements,
        company_profile, benefits, metadata (all optional).

        Args:
            postings: List of job posting dicts

        Returns:
            List of result dicts (same format as predict_single)
        """
        results = []
        for i, post in enumerate(postings):
            result = self.predict_single(
                title=post.get("title", ""),
                description=post.get("description", ""),
                requirements=post.get("requirements", ""),
                company_profile=post.get("company_profile", ""),
                benefits=post.get("benefits", ""),
                metadata=post.get("metadata"),
            )
            result["index"] = i
            results.append(result)

        fake_count = sum(1 for r in results if r["label"] == "FAKE")
        logger.info(f"Batch prediction: {len(results)} postings, "
                    f"{fake_count} flagged as FAKE ({fake_count/len(results)*100:.1f}%)")
        return results

    # ── Helper ─────────────────────────────────────────────────────────────
    @staticmethod
    def _get_risk_level(prob: float) -> str:
        """Map probability to a human-readable risk level."""
        for level, threshold in _THRESHOLDS.items():
            if prob >= threshold:
                return level
        return "VERY LOW RISK"

    def __repr__(self):
        return f"JobPostingPredictor(model={self.model_name})"


# ── Factory Function ──────────────────────────────────────────────────────────
def load_predictor(model_name: str = "logistic_regression",
                   models_dir: str = "models") -> JobPostingPredictor:
    """
    Load a saved model + TF-IDF and return a ready-to-use predictor.

    Args:
        model_name: E.g. "logistic_regression", "random_forest", "xgboost"
        models_dir: Directory containing saved .joblib files

    Returns:
        JobPostingPredictor instance
    """
    safe_name  = model_name.lower().replace(" ", "_")
    model_path = Path(models_dir) / f"{safe_name}_model.joblib"
    tfidf_path = Path(models_dir) / "tfidf_vectorizer.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run the training notebook or train.py first."
        )

    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)

    logger.info(f"Predictor ready: {model_name}")
    return JobPostingPredictor(model, tfidf, model_name=model_name)


# ── Pretty Print Result ───────────────────────────────────────────────────────
def print_result(result: dict) -> None:
    """Print prediction result in a formatted, readable way."""
    label      = result["label"]
    confidence = result.get("confidence")
    risk       = result.get("risk_level", "UNKNOWN")

    icon = "🚨" if label == "FAKE" else "✅"
    bar_len  = int((confidence or 0) * 30)
    conf_bar = "█" * bar_len + "░" * (30 - bar_len)

    print("\n" + "─" * 52)
    print(f"  {icon}  VERDICT  :  {label}")
    if confidence is not None:
        print(f"  📊  CONFIDENCE:  {confidence:.1%}")
        print(f"  🎯  RISK LEVEL:  {risk}")
        print(f"  [{conf_bar}]")
    print(f"  🤖  MODEL     :  {result['model']}")
    print("─" * 52 + "\n")


# ── CLI Entry Point ───────────────────────────────────────────────────────────
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Fake Job Posting Detector — Prediction CLI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--model", default="logistic_regression",
                        help="Model name (default: logistic_regression)")
    parser.add_argument("--models_dir", default="models",
                        help="Directory with saved models (default: models/)")
    parser.add_argument("--title", default="",
                        help="Job title")
    parser.add_argument("--description", default="",
                        help="Job description")
    parser.add_argument("--requirements", default="",
                        help="Job requirements")
    parser.add_argument("--company_profile", default="",
                        help="Company profile")
    parser.add_argument("--benefits", default="",
                        help="Job benefits")
    parser.add_argument("--json_file", default=None,
                        help="Path to JSON file with a list of job postings "
                             "for batch prediction")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()

    predictor = load_predictor(args.model, args.models_dir)

    if args.json_file:
        # ── Batch mode ──────────────────────────────────────────────────────
        with open(args.json_file) as f:
            postings = json.load(f)
        results = predictor.predict_batch(postings)
        for r in results:
            print(f"[{r['index']}] {r['label']}  (confidence: {r.get('confidence', 'N/A')})")
    else:
        # ── Single mode ─────────────────────────────────────────────────────
        if not any([args.title, args.description, args.requirements,
                    args.company_profile, args.benefits]):
            # Demo mode: run two built-in examples
            print("\n⚡ No input provided — running demo examples...\n")

            examples = [
                {
                    "title": "Senior Data Scientist",
                    "description": (
                        "We are a Fortune 500 company looking for a Senior Data Scientist "
                        "to join our growing analytics team. You will work with large "
                        "datasets to extract insights and build predictive models."
                    ),
                    "requirements": (
                        "5+ years experience with Python, R, SQL, and machine learning frameworks. "
                        "Strong communication skills. Masters or PhD preferred."
                    ),
                    "company_profile": (
                        "Acme Analytics Inc. is a leading provider of business intelligence "
                        "solutions founded in 2005 with over 2000 employees worldwide."
                    ),
                },
                {
                    "title": "Work From Home — Earn $5000/week GUARANTEED",
                    "description": (
                        "Amazing opportunity!! We need enthusiastic people to work from home. "
                        "NO experience needed!! Send us your CV and bank account details to "
                        "receive your starter kit. Act now — limited spots available!!!"
                    ),
                    "requirements": (
                        "No requirements!! Everyone is welcome. Just send money for training material."
                    ),
                    "company_profile": "",
                },
            ]

            for i, ex in enumerate(examples, 1):
                print(f"Example {i}: '{ex['title']}'")
                result = predictor.predict_single(**ex)
                print_result(result)
        else:
            result = predictor.predict_single(
                title=args.title,
                description=args.description,
                requirements=args.requirements,
                company_profile=args.company_profile,
                benefits=args.benefits,
            )
            print_result(result)