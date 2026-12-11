"""Train and run a GloVe-initialized target-dependent BiLSTM sentiment model."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import random
import re
import warnings
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG: dict[str, Any] = {
    "train_data": PROJECT_ROOT / "data/processed/mstds_twitter_target.csv",
    "train_raw": None,
    "test_raw": None,
    "glove_path": PROJECT_ROOT / "data/glove.twitter.27B.200d.pkl/glove.twitter.27B.200d.pkl",
    "output_dir": PROJECT_ROOT / "artifacts",
    "checkpoint_name": "best_td_bilstm.pt",
    "cache_name": "glove_cache.pt",
    "embedding_dim": 200,
    "hidden_dim": 128,
    "max_sequence_length": 128,
    "batch_size": 64,
    "epochs": 50,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "dropout": 0.5,
    "freeze_embeddings": True,
    "validation_fraction": 0.2,
    "early_stopping_patience": 8,
    "gradient_clip_norm": 5.0,
    "seed": 42,
    "num_workers": 0,
}

LABELS = ("negative", "neutral", "positive")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
TOKEN_RE = re.compile(
    r"<url>|@[\w]+|#[\w]+|[\w]+(?:['’][\w]+)*|[^\w\s]",
    flags=re.UNICODE,
)
LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True)
class Example:
    tweet: str
    target: str
    label: int
    split: str | None = None

def split_camel_case_hashtags(text: str) -> str:
    """Separate CamelCase words inside hashtags without dropping the hash."""
    def split_tag(match: re.Match[str]) -> str:
        tag = match.group(0)
        body = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", tag[1:])
        return "#" + body

    return re.sub(r"#[A-Za-z0-9_]+", split_tag, text)

def tokenize(text: str) -> list[str]:
    text = URL_RE.sub(" <url> ", str(text))
    text = split_camel_case_hashtags(text).lower()
    return TOKEN_RE.findall(text)

def split_around_target(tweet: str, target: str) -> tuple[list[str], list[str], bool]:
    """Return overlapping left/right token contexts and whether target was found."""
    tokens = tokenize(tweet)
    target_tokens = tokenize(target)
    if not tokens:
        tokens = ["<unk>"]
    if not target_tokens:
        return tokens, tokens, False
    width = len(target_tokens)
    start = next(
        (i for i in range(len(tokens) - width + 1)
         if tokens[i:i + width] == target_tokens),
        None,
    )
    if start is None:

        return tokens, tokens, False
    end = start + width
    return tokens[:end], tokens[start:], True

def _label_id(value: Any, numeric_format: str = "auto") -> int | None:
    raw = str(value).strip().lower()
    if raw in {"conflict", "nan", "none", ""}:
        return None
    if raw in LABEL_TO_ID:
        return LABEL_TO_ID[raw]
    if numeric_format == "dong" or (numeric_format == "auto" and raw == "-1"):
        mapping = {"-1": 0, "0": 1, "1": 2}
    else:

        mapping = {"0": 0, "1": 1, "2": 2}
    return mapping.get(raw)

def load_raw(path: Path) -> list[Example]:
    """Read Dong's three-line rows and map -1/0/1 to class IDs 0/1/2."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) % 3:
        raise ValueError(f"{path} has {len(lines)} lines; Dong .raw files need 3 lines per row")
    rows: list[Example] = []
    for row_index in range(0, len(lines), 3):
        marked_tweet, target, raw_label = lines[row_index:row_index + 3]
        label = _label_id(raw_label, "dong")
        if label is None:
            continue
        target = target.strip()
        tweet = marked_tweet.replace("$T$", target)
        rows.append(Example(tweet=tweet, target=target, label=label))
    if not rows:
        raise ValueError(f"No labeled examples were found in {path}")
    return rows

def load_csv(path: Path, numeric_format: str = "auto") -> list[Example]:
    """Read tweet/target/label CSVs and the project's text/span/label files."""
    frame = pd.read_csv(path)
    tweet_column = "tweet" if "tweet" in frame else "text" if "text" in frame else None
    target_column = "target" if "target" in frame else "span" if "span" in frame else None
    missing = [name for name, value in (("tweet/text", tweet_column),
                                        ("target/span", target_column),
                                        ("label", "label" if "label" in frame else None)) if value is None]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
    if numeric_format == "auto":
        values = set(frame["label"].dropna().astype(str).str.strip().str.lower())
        if "-1" in values:
            numeric_format = "dong"
        else:
            numeric_format = "project"
    rows: list[Example] = []
    dropped = Counter()
    for row in frame.itertuples(index=False, name=None):
        record = dict(zip(frame.columns, row))
        tweet, target = record[tweet_column], record[target_column]
        label = _label_id(record["label"], numeric_format)
        if pd.isna(tweet) or not str(tweet).strip():
            dropped["empty tweet"] += 1
            continue
        if pd.isna(target) or not str(target).strip():
            dropped["empty target"] += 1
            continue
        if label is None:
            dropped[str(record["label"])] += 1
            continue
        split = str(record["split"]).lower().strip() if "split" in record else None
        if split in {"", "nan", "none"}:
            split = None
        rows.append(Example(str(tweet).strip(), str(target).strip(), label, split))
    if dropped:
        warnings.warn(f"Dropped CSV rows: {dict(dropped)}", stacklevel=2)
    if not rows:
        raise ValueError(f"No usable labeled examples were found in {path}")
    return rows

def load_examples(csv_path: Path | None = None, train_raw: Path | None = None,
                  test_raw: Path | None = None,
                  numeric_format: str = "auto") -> tuple[list[Example], list[Example] | None]:
    if train_raw:
        train = load_raw(train_raw)
        test = load_raw(test_raw) if test_raw else None
        return train, test
    if not csv_path:
        raise ValueError("Provide a CSV path or a Dong training .raw file")
    rows = load_csv(csv_path, numeric_format)
    if any(row.split for row in rows):
        train = [row for row in rows if row.split in {"train", "validation"}]
        test = [row for row in rows if row.split == "test"]
        if train and test:
            return train, test
    return rows, None

def grouped_train_validation(examples: list[Example], seed: int,
                             validation_fraction: float) -> tuple[list[Example], list[Example]]:
    labels = np.asarray([row.label for row in examples])
    groups = np.asarray([row.tweet for row in examples])

    folds = max(2, min(10, round(1 / validation_fraction)))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    train_indices, validation_indices = next(splitter.split(np.zeros(len(labels)), labels, groups))
    return ([examples[int(i)] for i in train_indices],
            [examples[int(i)] for i in validation_indices])

def build_vocab(examples: Iterable[Example], max_size: int = 50_000) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in examples:
        counts.update(tokenize(row.tweet))
        counts.update(tokenize(row.target))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in counts.most_common(max_size):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab

def _vocab_fingerprint(vocab: dict[str, int]) -> str:
    payload = "\n".join(f"{token}\t{index}" for token, index in sorted(vocab.items(), key=lambda x: x[1]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def _load_pickle_vectors(path: Path, vocab: dict[str, int], matrix: torch.Tensor) -> int:
    with path.open("rb") as source:
        vectors = pickle.load(source, encoding="latin1")
    if not isinstance(vectors, dict):
        raise TypeError("GloVe pickle must contain a token-to-vector dictionary")
    found = 0
    for token, index in vocab.items():
        if index < 2:
            continue
        vector = vectors.get(token)
        if vector is None:
            vector = vectors.get(token.encode("utf-8"))
        if vector is None:
            continue
        vector = torch.as_tensor(np.asarray(vector), dtype=torch.float32)
        if vector.ndim != 1 or vector.numel() != matrix.shape[1]:
            raise ValueError(f"GloVe vector for {token!r} is not {matrix.shape[1]}-dimensional")
        matrix[index] = vector
        found += 1
    del vectors
    return found

def _load_text_vectors(path: Path, vocab: dict[str, int], matrix: torch.Tensor) -> int:
    wanted = {token: index for token, index in vocab.items() if index >= 2}
    found: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            parts = line.rstrip().split()
            if not parts or parts[0] not in wanted:
                continue
            if len(parts) != matrix.shape[1] + 1:
                continue
            try:
                vector = torch.tensor([float(value) for value in parts[1:]], dtype=torch.float32)
            except ValueError:
                continue
            matrix[wanted[parts[0]]] = vector
            found.add(parts[0])
    return len(found)

def load_embedding_matrix(vocab: dict[str, int], glove_path: Path | None,
                          cache_path: Path, embedding_dim: int = 200,
                          seed: int = 42) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load or build a filtered GloVe cache; return random rows only for OOVs."""
    source_fingerprint: dict[str, Any] | None = None
    if glove_path and glove_path.is_file():
        stat = glove_path.stat()
        source_fingerprint = {"path": str(glove_path.resolve()), "size": stat.st_size,
                              "mtime_ns": stat.st_mtime_ns}
    metadata = {"vocab_sha256": _vocab_fingerprint(vocab),
                "source": source_fingerprint, "embedding_dim": embedding_dim}
    if cache_path.exists():
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if cached.get("metadata") == metadata:
                if cached["stats"].get("random_fallback"):
                    warnings.warn("Cached embeddings use random initialization because GloVe was unavailable.",
                                  stacklevel=2)
                return cached["matrix"], {"cache_hit": True, **cached["stats"]}
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            LOGGER.warning("Ignoring invalid GloVe cache at %s", cache_path)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.empty((len(vocab), embedding_dim), dtype=torch.float32)
    matrix.uniform_(-0.25, 0.25, generator=generator)
    matrix[0].zero_()
    used_random = not source_fingerprint
    found = 0
    if source_fingerprint:
        try:
            if glove_path.suffix.lower() in {".pkl", ".pickle"}:
                found = _load_pickle_vectors(glove_path, vocab, matrix)
            else:
                found = _load_text_vectors(glove_path, vocab, matrix)
            used_random = False
            if found == 0:
                warnings.warn("No vocabulary vectors matched the GloVe file; using random embeddings.",
                              stacklevel=2)
                used_random = True
        except (OSError, EOFError, pickle.UnpicklingError, TypeError, ValueError, MemoryError) as exc:
            warnings.warn(f"Could not read GloVe vectors ({exc}); using random embeddings.", stacklevel=2)
            used_random = True
            matrix.uniform_(-0.25, 0.25, generator=generator)
            matrix[0].zero_()
            found = 0
    else:
        warnings.warn("GloVe file was not found; using random embeddings.", stacklevel=2)
    matrix[0].zero_()
    stats = {"vectors_found": found, "vocabulary_size": len(vocab),
             "coverage": found / max(1, len(vocab) - 2), "random_fallback": used_random}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save({"metadata": metadata, "matrix": matrix, "stats": stats}, temporary)
    temporary.replace(cache_path)
    return matrix, {"cache_hit": False, **stats}

class TargetPairDataset(Dataset):
    def __init__(self, examples: list[Example], vocab: dict[str, int], max_length: int):
        self.examples = examples
        self.vocab = vocab
        self.max_length = max_length
        self.target_matches = 0

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        row = self.examples[index]
        left, right, found = split_around_target(row.tweet, row.target)
        self.target_matches += int(found)
        left = left[-self.max_length:]
        right = right[:self.max_length]
        left_ids = [self.vocab.get(token, 1) for token in left] or [1]
        right_ids = [self.vocab.get(token, 1) for token in right] or [1]
        return (torch.tensor(left_ids, dtype=torch.long), torch.tensor(right_ids, dtype=torch.long),
                row.label, int(found))

def collate_pairs(batch: list[tuple[torch.Tensor, torch.Tensor, int, int]]) -> tuple:
    left, right, labels, matches = zip(*batch)
    left_lengths = torch.tensor([len(seq) for seq in left], dtype=torch.long)
    right_lengths = torch.tensor([len(seq) for seq in right], dtype=torch.long)
    return (pad_sequence(left, batch_first=True, padding_value=0), left_lengths,
            pad_sequence(right, batch_first=True, padding_value=0), right_lengths,
            torch.tensor(labels, dtype=torch.long), torch.tensor(matches, dtype=torch.long))

class TDBiLSTM(nn.Module):
    def __init__(self, embedding_matrix: torch.Tensor, hidden_dim: int = 128,
                 dropout: float = 0.5, freeze_embeddings: bool = True):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=0,
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.left_bilstm = nn.LSTM(embedding_matrix.shape[1], hidden_dim, batch_first=True,
                                   bidirectional=True)
        self.right_bilstm = nn.LSTM(embedding_matrix.shape[1], hidden_dim, batch_first=True,
                                    bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 4, 3)

    def _encode(self, ids: torch.Tensor, lengths: torch.Tensor,
                lstm: nn.LSTM) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(ids))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (hidden, _) = lstm(packed)
        return torch.cat((hidden[-2], hidden[-1]), dim=1)

    def forward(self, left_ids: torch.Tensor, left_lengths: torch.Tensor,
                right_ids: torch.Tensor, right_lengths: torch.Tensor) -> torch.Tensor:
        left = self._encode(left_ids, left_lengths, self.left_bilstm)
        right = self._encode(right_ids, right_lengths, self.right_bilstm)
        return self.classifier(self.dropout(torch.cat((left, right), dim=1)))

def _evaluate(model: TDBiLSTM, loader: DataLoader, device: torch.device) -> tuple[list[int], list[int], list[list[float]], int, int]:
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []
    probabilities: list[list[float]] = []
    matches = total = 0
    with torch.inference_mode():
        for left, left_len, right, right_len, labels, found in loader:
            logits = model(left.to(device), left_len, right.to(device), right_len)
            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(logits.double().softmax(dim=1).cpu().tolist())
            matches += int(found.sum())
            total += len(found)
    return actual, predicted, probabilities, matches, total

def _label_metrics(actual: list[int], predicted: list[int],
                   probabilities: list[list[float]]) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=[0, 1, 2], average="macro",
                                    zero_division=0)),
        "log_loss": float(log_loss(actual, probabilities, labels=[0, 1, 2])),
        "classification_report": classification_report(
            actual, predicted, labels=[0, 1, 2], target_names=list(LABELS),
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
    }

def train_model(train_examples: list[Example], validation_examples: list[Example],
                test_examples: list[Example], config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = {**CONFIG, **(config or {})}
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = build_vocab(train_examples)
    output_dir = Path(cfg["output_dir"])
    cache_path = output_dir / cfg["cache_name"]
    embeddings, embedding_stats = load_embedding_matrix(
        vocab, Path(cfg["glove_path"]) if cfg.get("glove_path") else None,
        cache_path, cfg["embedding_dim"], cfg["seed"],
    )
    model = TDBiLSTM(embeddings, cfg["hidden_dim"], cfg["dropout"], cfg["freeze_embeddings"]).to(device)
    train_set = TargetPairDataset(train_examples, vocab, cfg["max_sequence_length"])
    validation_set = TargetPairDataset(validation_examples, vocab, cfg["max_sequence_length"])
    test_set = TargetPairDataset(test_examples, vocab, cfg["max_sequence_length"])
    common = {"batch_size": cfg["batch_size"], "num_workers": cfg["num_workers"],
              "collate_fn": collate_pairs}
    train_loader = DataLoader(train_set, shuffle=True, **common)
    validation_loader = DataLoader(validation_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)

    train_labels = np.asarray([row.label for row in train_examples])
    present_classes = np.unique(train_labels)
    class_weights = np.ones(3, dtype=np.float32)
    class_weights[present_classes] = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=train_labels,
    )
    criterion = nn.CrossEntropyLoss(torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / cfg["checkpoint_name"]
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running_loss = 0.0
        for left, left_len, right, right_len, labels, _ in train_loader:
            left, right, labels = left.to(device), right.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(left, left_len, right, right_len), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip_norm"])
            optimizer.step()
            running_loss += float(loss.detach())
        val_actual, val_pred, _, val_matches, val_total = _evaluate(model, validation_loader, device)
        val_f1 = float(f1_score(val_actual, val_pred, labels=[0, 1, 2], average="macro",
                                zero_division=0))
        scheduler.step(val_f1)
        history.append({"epoch": epoch, "train_loss": running_loss / max(1, len(train_loader)),
                        "validation_macro_f1": val_f1})
        print(f"epoch={epoch} loss={history[-1]['train_loss']:.4f} "
              f"val_macro_f1={val_f1:.4f} target_matches={val_matches}/{val_total}")
        if val_f1 > best_f1:
            best_f1, best_epoch, stale_epochs = val_f1, epoch, 0
            payload = {
                "state_dict": {key: value.detach().cpu().clone()
                               for key, value in model.state_dict().items()},
                "vocab": vocab, "labels": list(LABELS), "config": {
                    "embedding_dim": cfg["embedding_dim"], "hidden_dim": cfg["hidden_dim"],
                    "dropout": cfg["dropout"], "freeze_embeddings": cfg["freeze_embeddings"],
                    "max_sequence_length": cfg["max_sequence_length"],
                },
                "embedding_stats": embedding_stats, "seed": cfg["seed"],
            }
            temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= cfg["early_stopping_patience"]:
                print(f"early_stopping epoch={epoch} best_epoch={best_epoch}")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_actual, test_predicted, test_probabilities, test_matches, test_total = _evaluate(
        model, test_loader, device,
    )
    metrics = {
        "model": "Target-Dependent BiLSTM", "dataset": cfg.get("dataset_name", "Dong Twitter"),
        "seed": cfg["seed"], "train_rows": len(train_examples),
        "validation_rows": len(validation_examples), "test_rows": len(test_examples),
        "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,
        "device": str(device), "embedding": {**embedding_stats,
                                               "source_path": str(cfg.get("glove_path", ""))},
        "target_matches": {"validation": {"found": val_matches, "total": val_total},
                           "test": {"found": test_matches, "total": test_total}},
        "history": history, **_label_metrics(test_actual, test_predicted, test_probabilities),
    }
    metric_path = output_dir / "bilstm_metrics.json"
    runs: dict[str, Any] = {"target_aware": metrics,
                           "tweet_only": {"status": "not_applicable",
                                          "message": "TD-BiLSTM requires a target."}}
    metric_payload = {"model": "td_bilstm", "data": str(cfg.get("data_path", "")),
                      "seed": cfg["seed"], "runs": runs}
    metric_path.write_text(json.dumps(metric_payload, indent=2), encoding="utf-8")
    print(f"test_accuracy={metrics['accuracy']:.4f} test_macro_f1={metrics['macro_f1']:.4f}")
    print(classification_report(test_actual, test_predicted, labels=[0, 1, 2],
                                target_names=list(LABELS), zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; negative, neutral, positive):")
    print(np.asarray(metrics["confusion_matrix"]))
    return metrics

class TDBiLSTMPredictor:
    def __init__(self, checkpoint_path: Path, device: torch.device | None = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.vocab = checkpoint["vocab"]
        self.config = checkpoint["config"]
        embeddings = torch.zeros((len(self.vocab), self.config["embedding_dim"]))
        self.model = TDBiLSTM(embeddings, self.config["hidden_dim"], self.config["dropout"],
                              self.config["freeze_embeddings"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, tweet: str, target: str) -> dict[str, Any]:
        left, right, target_found = split_around_target(tweet, target)
        limit = self.config["max_sequence_length"]
        left_ids = [self.vocab.get(token, 1) for token in left[-limit:]] or [1]
        right_ids = [self.vocab.get(token, 1) for token in right[:limit]] or [1]
        left_tensor = torch.tensor([left_ids], dtype=torch.long, device=self.device)
        right_tensor = torch.tensor([right_ids], dtype=torch.long, device=self.device)
        logits = self.model(left_tensor, torch.tensor([len(left_ids)]), right_tensor,
                            torch.tensor([len(right_ids)]))
        values = logits.softmax(dim=1)[0].cpu().tolist()
        probabilities = {label: float(values[index]) for index, label in enumerate(LABELS)}
        prediction = max(probabilities, key=probabilities.get)
        return {"sentiment": prediction, "probabilities": probabilities,
                "confidence": probabilities[prediction], "target_found": target_found}

def predict_sentiment(tweet: str, target: str,
                      checkpoint_path: Path | None = None) -> dict[str, Any]:
    checkpoint = checkpoint_path or (Path(CONFIG["output_dir"]) / CONFIG["checkpoint_name"])
    result = TDBiLSTMPredictor(checkpoint).predict(tweet, target)
    print(f"Predicted class: {result['sentiment'].title()}")
    print("Class probabilities: " + json.dumps(result["probabilities"], sort_keys=True))
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GloVe Twitter target-dependent BiLSTM")
    parser.add_argument("--data", type=Path, default=Path(CONFIG["train_data"]))
    parser.add_argument("--train-raw", type=Path)
    parser.add_argument("--test-raw", type=Path)
    parser.add_argument("--glove", type=Path, default=Path(CONFIG["glove_path"]))
    parser.add_argument("--output", type=Path, default=Path(CONFIG["output_dir"]))
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--unfreeze-embeddings", action="store_true")
    parser.add_argument("--csv-label-format", choices=("auto", "dong", "project"), default="auto")
    args = parser.parse_args()

    if args.test_raw and not args.train_raw:
        parser.error("--test-raw requires --train-raw")
    provided_validation: list[Example] = []
    if args.train_raw:
        train_examples = load_raw(args.train_raw)
        test_examples = load_raw(args.test_raw) if args.test_raw else None
    else:
        if not args.data.exists() and args.data.resolve() == Path(CONFIG["train_data"]).resolve():
            from .train_hf_twitter import download_twitter_pairs

            download_twitter_pairs(args.data)
        train_examples, test_examples = load_examples(
            args.data, numeric_format=args.csv_label_format,
        )
        provided_validation = [row for row in train_examples if row.split == "validation"]
        if provided_validation:
            train_examples = [row for row in train_examples if row.split == "train"]
            if not train_examples:
                raise ValueError("CSV validation split is present but no train rows were found")
    if not test_examples:
        train_examples, test_examples = grouped_train_validation(
            train_examples, args.seed, 0.2,
        )
        provided_validation = []
    if provided_validation:
        validation_examples = provided_validation
    else:
        train_examples, validation_examples = grouped_train_validation(
            train_examples, args.seed, CONFIG["validation_fraction"],
        )
    if not test_examples:
        raise ValueError("A labeled test split or enough labeled rows to create one is required")
    cfg = {**CONFIG, "data_path": str(args.train_raw or args.data), "glove_path": args.glove,
           "output_dir": args.output, "epochs": args.epochs, "seed": args.seed,
           "freeze_embeddings": not args.unfreeze_embeddings}
    metrics = train_model(train_examples, validation_examples, test_examples, cfg)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))

    demo_tweet = "The camera is fantastic, but the battery is awful."
    predictor = TDBiLSTMPredictor(args.output / cfg["checkpoint_name"])
    for target in ("camera", "battery"):
        result = predictor.predict(demo_tweet, target)
        print(f"Target={target}: {result['sentiment']} {result['probabilities']}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
