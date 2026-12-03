import logging
import pickle
import re
from pathlib import Path
from typing import Any

import joblib

LABELS = ("positive", "neutral", "negative")
logger = logging.getLogger(__name__)
POSITIVE_WORDS = {
    "amazing", "excellent", "fantastic", "love", "great", "good", "wonderful", "best",
    "fast", "useful", "enjoy", "beautiful", "sharp", "pleasure", "surprisingly",
}
NEGATIVE_WORDS = {
    "awful", "bad", "terrible", "hate", "horrible", "poor", "worst", "ridiculous",
    "crashes", "broken", "late", "drains", "weak", "disappointed", "expensive",
}
NEGATORS = {"not", "never", "no", "isn't", "wasn't", "don't", "doesn't", "didn't"}


def clean_text(text: str) -> str:
    """Minimal tweet-aware normalization; preserve emoji, hashtags and negation."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class Predictor:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.artifacts: dict[str, Any] = {}
        for mode in ("target_aware", "tweet_only"):
            path = model_dir / f"bernoulli_nb_{mode}.joblib"
            if not path.exists():
                path = model_dir / f"nb_{mode}.joblib"  # backward compatibility for older local models
            if path.exists():
                try:
                    self.artifacts[mode] = joblib.load(path)
                except (OSError, ValueError, EOFError, ImportError, AttributeError, pickle.UnpicklingError) as exc:
                    # A stale/incompatible artifact must not break the offline demo.
                    logger.warning("Could not load model artifact %s: %s", path, exc)
                    continue

    @property
    def model_name(self) -> str:
        if not self.artifacts:
            return "demo_lexicon"
        return "bernoulli_nb" if any(
            (self.model_dir / f"bernoulli_nb_{mode}.joblib").exists()
            for mode in ("target_aware", "tweet_only")
        ) else "multinomial_nb"

    def predict(self, text: str, target: str, mode: str = "target_aware") -> dict[str, Any]:
        cleaned = clean_text(text)
        artifact = self.artifacts.get(mode)
        if artifact:
            value = f"{target} [SEP] {cleaned}" if mode == "target_aware" else cleaned
            distribution = artifact.predict_proba([value])[0]
            probabilities = {label: 0.0 for label in LABELS}
            for label, probability in zip(artifact.classes_, distribution):
                probabilities[str(label)] = float(probability)
            model_name = "bernoulli_nb" if (self.model_dir / f"bernoulli_nb_{mode}.joblib").exists() else "multinomial_nb"
        else:
            probabilities = self._lexicon(cleaned)
            model_name = "demo_lexicon"
        sentiment = max(probabilities, key=probabilities.get)
        return {
            "text": text,
            "target": target,
            "sentiment": sentiment,
            "confidence": probabilities[sentiment],
            "probabilities": probabilities,
            "model": model_name,
        }

    @staticmethod
    def _lexicon(text: str) -> dict[str, float]:
        tokens = re.findall(r"[\w']+", text.lower())
        positive = negative = 0
        for index, token in enumerate(tokens):
            negated = any(word in NEGATORS for word in tokens[max(0, index - 3):index])
            if token in POSITIVE_WORDS:
                if negated:
                    negative += 1
                else:
                    positive += 1
            if token in NEGATIVE_WORDS:
                if negated:
                    positive += 1
                else:
                    negative += 1
        if positive == negative:
            # Keep a conservative neutral default when the tiny lexicon has no signal.
            return {"positive": 0.12, "neutral": 0.76, "negative": 0.12}
        if positive > negative:
            strength = min(0.82, 0.58 + 0.08 * (positive - negative))
            return {"positive": strength, "neutral": 1 - strength, "negative": 0.0}
        strength = min(0.82, 0.58 + 0.08 * (negative - positive))
        return {"positive": 0.0, "neutral": 1 - strength, "negative": strength}
