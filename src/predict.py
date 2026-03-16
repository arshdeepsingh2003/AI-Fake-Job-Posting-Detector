"""Inference interface for fake job posting detection."""

from typing import Any

import joblib


def load_model(path: str) -> Any:
    """Load a saved model artifact."""
    return joblib.load(path)


def predict(model: Any, texts: list[str]) -> list[Any]:
    """Run inference on a list of texts."""
    return model.predict(texts)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Predict fake job postings")
    parser.add_argument("--model", required=True, help="Path to trained model artifact")
    parser.add_argument("--text", required=True, help="Job description text to classify")
    args = parser.parse_args()

    model = load_model(args.model)
    preds = predict(model, [args.text])
    print(preds[0])


if __name__ == "__main__":
    main()
