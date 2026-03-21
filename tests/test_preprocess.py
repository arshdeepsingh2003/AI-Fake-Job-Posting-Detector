"""Unit tests for preprocessing pipeline."""

"""
tests/test_preprocess.py
========================
Unit tests for the preprocessing pipeline.

Run with:
    pytest tests/ -v
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import preprocess_text


class TestPreprocessText:
    """Tests for the core NLP preprocessing function."""

    def test_lowercasing(self):
        """Text should be converted to lowercase."""
        result = preprocess_text("Hello World PYTHON")
        assert result == result.lower()

    def test_url_removal(self):
        """URLs should be stripped from text."""
        result = preprocess_text("Visit https://example.com for details")
        assert "example" not in result
        assert "http" not in result

    def test_html_tag_removal(self):
        """HTML tags should be removed."""
        result = preprocess_text("<p>Great <b>opportunity</b></p>")
        assert "<" not in result
        assert ">" not in result

    def test_punctuation_removal(self):
        """Punctuation should be removed."""
        result = preprocess_text("Hello, world! Amazing... job?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_stopword_removal(self):
        """Common English stopwords should be removed."""
        result = preprocess_text("We are looking for a talented engineer")
        # 'we', 'are', 'for', 'a' are all stopwords
        tokens = result.split()
        common_stopwords = {"we", "are", "for", "a", "the", "is"}
        overlap = set(tokens) & common_stopwords
        assert len(overlap) == 0, f"Stopwords found: {overlap}"

    def test_empty_string(self):
        """Empty string should return empty string."""
        assert preprocess_text("") == ""

    def test_none_handling(self):
        """None input should return empty string."""
        assert preprocess_text(None) == ""

    def test_numbers_removed(self):
        """Numeric digits should be removed."""
        result = preprocess_text("Earn 5000 dollars per week in 2025")
        assert "5000" not in result
        assert "2025" not in result

    def test_lemmatization(self):
        """Words should be lemmatized to base form."""
        result = preprocess_text("running runners runs")
        tokens = result.split()
        # 'runs' and 'running' should lemmatize to 'run'
        assert "run" in tokens

    def test_fraud_keywords_retained(self):
        """Key fraud-signal words should survive preprocessing."""
        result = preprocess_text(
            "Amazing guaranteed opportunity earn money send bank wire"
        )
        # At least some fraud signal words should remain
        retained = [w for w in ["amaz", "guarante", "opportun",
                                  "earn", "money", "bank", "wire"]
                    if any(w in t for t in result.split())]
        assert len(retained) > 0

    def test_real_job_keywords_retained(self):
        """Domain-specific technical words should be kept."""
        result = preprocess_text("Python machine learning experience required")
        assert "python" in result
        assert "machin" in result or "machine" in result


class TestPreprocessFraudSignals:
    """Smoke tests that fraud-typical phrases preprocess meaningfully."""

    def test_typical_fraud_phrase(self):
        """Typical fraud phrase should produce tokens."""
        phrase = ("Work from home!! Earn $5000/week GUARANTEED!! "
                  "NO experience needed!!! Send bank details URGENTLY!!!")
        result = preprocess_text(phrase)
        assert len(result) > 0
        assert isinstance(result, str)

    def test_typical_real_phrase(self):
        """Typical legitimate phrase should produce tokens."""
        phrase = ("Senior Software Engineer with 5+ years of experience "
                  "in Python, AWS, and distributed systems required.")
        result = preprocess_text(phrase)
        assert "senior" in result
        assert "softwar" in result or "software" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
