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
        self.lstm_models: dict[str, dict[str, Any]] = {}
        self.bert_models: dict[str, dict[str, Any]] = {}
        self.td_bilstm: Any | None = None
        for mode in ("target_aware", "tweet_only"):
            path = model_dir / f"bernoulli_nb_{mode}.joblib"
            if not path.exists():
                path = model_dir / f"nb_{mode}.joblib"  
            if path.exists():
                try:
                    self.artifacts[mode] = joblib.load(path)
                except (OSError, ValueError, EOFError, ImportError, AttributeError, pickle.UnpicklingError) as exc:

                    logger.warning("Could not load model artifact %s: %s", path, exc)
                    continue
        self._load_td_bilstm()
        if self.td_bilstm is None:
            self._load_lstm_models()
        self._load_bert_models()

    def _load_td_bilstm(self) -> None:
        checkpoint = self.model_dir / "best_td_bilstm.pt"
        if not checkpoint.exists():
            return
        try:
            from .training.td_bilstm import TDBiLSTMPredictor

            self.td_bilstm = TDBiLSTMPredictor(checkpoint)
        except (OSError, EOFError, ValueError, ImportError, RuntimeError, KeyError,
                TypeError, pickle.UnpicklingError) as exc:
            logger.warning("Could not load TD-BiLSTM checkpoint %s: %s", checkpoint, exc)

    def _load_lstm_models(self) -> None:
        paths = {mode: self.model_dir / f"bilstm_{mode}" / "model.pt"
                 for mode in ("target_aware", "tweet_only")}
        if not any(path.exists() for path in paths.values()):
            return
        try:
            import torch

            from .training.train_deep import LstmNet

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            for mode, path in paths.items():
                if not path.exists():
                    continue
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                model = LstmNet(len(checkpoint["vocab"])).to(device)
                model.load_state_dict(checkpoint["state_dict"])
                model.eval()
                self.lstm_models[mode] = {"model": model, "vocab": checkpoint["vocab"],
                                          "max_len": checkpoint.get("max_len", 128),
                                          "device": device, "torch": torch}
        except (OSError, ValueError, ImportError, RuntimeError, KeyError, TypeError) as exc:
            logger.warning("Could not load BiLSTM artifacts: %s", exc)
            self.lstm_models.clear()

    def _load_bert_models(self) -> None:
        paths = {mode: self.model_dir / f"bert_{mode}"
                 for mode in ("target_aware", "tweet_only")}
        if not any((path / "config.json").exists() for path in paths.values()):
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            for mode, path in paths.items():
                if not (path / "config.json").exists():
                    continue
                tokenizer = AutoTokenizer.from_pretrained(path)
                model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
                model.eval()
                self.bert_models[mode] = {"model": model, "tokenizer": tokenizer,
                                          "device": device, "torch": torch}
        except (OSError, ValueError, ImportError, RuntimeError, KeyError) as exc:
            logger.warning("Could not load BERT artifacts: %s", exc)
            self.bert_models.clear()

    def predict_models(self, text: str, target: str, mode: str) -> dict[str, dict[str, Any] | None]:
        """Return one prediction per trained model; unavailable models map to None."""
        predictions: dict[str, dict[str, Any] | None] = {
            "Naive Bayes": None, "BiLSTM": None, "BERT": None,
        }
        if mode in self.artifacts:
            predictions["Naive Bayes"] = self.predict(text, target, mode)
        if mode == "target_aware" and self.td_bilstm is not None:
            result = self.td_bilstm.predict(text, target)
            predictions["BiLSTM"] = {
                "text": text, "target": target, "sentiment": result["sentiment"],
                "confidence": result["confidence"], "probabilities": result["probabilities"],
                "model": "TD-BiLSTM", "target_found": result["target_found"],
            }
        elif mode == "target_aware" and mode in self.lstm_models:
            predictions["BiLSTM"] = self._predict_lstm(text, target, mode)
        if mode in self.bert_models:
            predictions["BERT"] = self._predict_bert(text, target, mode)
        return predictions

    def _predict_lstm(self, text: str, target: str, mode: str) -> dict[str, Any]:
        import torch

        from .training.train_deep import token_list

        artifact = self.lstm_models[mode]
        value = f"{target} SEP {text}" if mode == "target_aware" else text
        tokens = token_list(value)[:artifact["max_len"]]
        vocab = artifact["vocab"]
        ids = [vocab.get(token, 1) for token in tokens]
        ids += [0] * (artifact["max_len"] - len(ids))
        with torch.inference_mode():
            logits = artifact["model"](torch.tensor([ids], device=artifact["device"]))
            probabilities = logits.softmax(dim=1)[0].cpu().tolist()
        return self._format_prediction(text, target, probabilities, "BiLSTM")

    def _predict_bert(self, text: str, target: str, mode: str) -> dict[str, Any]:
        artifact = self.bert_models[mode]
        tokenizer = artifact["tokenizer"]
        if mode == "target_aware":
            encoded = tokenizer(target, text, truncation=True, padding="max_length",
                                max_length=128, return_tensors="pt")
        else:
            encoded = tokenizer(text, truncation=True, padding="max_length",
                                max_length=128, return_tensors="pt")
        encoded = {key: value.to(artifact["device"]) for key, value in encoded.items()}
        with artifact["torch"].inference_mode():
            logits = artifact["model"](**encoded).logits
            probabilities = logits.softmax(dim=1)[0].cpu().tolist()
        return self._format_prediction(text, target, probabilities, "BERT")

    @staticmethod
    def _format_prediction(text: str, target: str, values: list[float], model: str) -> dict[str, Any]:
        probabilities = {label: float(value) for label, value in zip(LABELS, values)}
        sentiment = max(probabilities, key=probabilities.get)
        return {"text": text, "target": target, "sentiment": sentiment,
                "confidence": probabilities[sentiment], "probabilities": probabilities,
                "model": model}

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

            return {"positive": 0.12, "neutral": 0.76, "negative": 0.12}
        if positive > negative:
            strength = min(0.82, 0.58 + 0.08 * (positive - negative))
            return {"positive": strength, "neutral": 1 - strength, "negative": 0.0}
        strength = min(0.82, 0.58 + 0.08 * (negative - positive))
        return {"positive": 0.0, "neutral": 1 - strength, "negative": strength}
