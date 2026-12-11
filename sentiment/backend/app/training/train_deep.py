"""Train BiLSTM or BERT models on identical tweet-only/target-aware splits.

Install the matching optional dependency group first: `pip install -e .[neural]` or
`pip install -e .[transformers]`. This script deliberately performs real training;
there are no bundled weights or benchmark claims.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..predictor import LABELS
from .train_nb import load_data

LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}

def score_report(y_true, y_pred, y_probabilities):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(3)), average="macro", zero_division=0)),
        "log_loss": float(log_loss(y_true, y_probabilities, labels=list(range(3)))),
        "classification_report": classification_report(
            y_true, y_pred, labels=list(range(3)), target_names=list(LABELS), output_dict=True,
            zero_division=0,
        ),
    }

def split_validation(train_frame, seed):
    if "split" in train_frame and "validation" in set(train_frame.split.dropna().str.lower()):
        return (train_frame[train_frame.split.str.lower() != "validation"],
                train_frame[train_frame.split.str.lower() == "validation"])
    return grouped_split(train_frame, seed, n_splits=7)

def grouped_split(frame, seed, n_splits=5):
    """Split by sentence so target rows from one sentence cannot leak across folds."""
    if frame.text.nunique() < n_splits:
        return train_test_split(
            frame, test_size=0.2, random_state=seed, stratify=frame.label,
        )
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_indices, held_out_indices = next(
        splitter.split(frame, frame.label, groups=frame.text)
    )
    return frame.iloc[train_indices].copy(), frame.iloc[held_out_indices].copy()

class LstmNet(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden=96, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.35)
        self.classifier = nn.Linear(hidden * 2, 3)

    def forward(self, ids):
        mask = (ids != 0).sum(dim=1).clamp(min=1)
        embedded = self.embedding(ids)
        packed = nn.utils.rnn.pack_padded_sequence(embedded, mask.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))

def token_list(value):
    return re.findall(r"#[\w]+|@[\w]+|[\w']+|[^\w\s]", value.lower())

class LstmDataset(Dataset):
    def __init__(self, frame, mode, vocab, max_len=128):
        self.frame, self.mode, self.vocab, self.max_len = frame, mode, vocab, max_len

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        tokens = token_list(f"{row.target} SEP {row.text}" if self.mode == "target_aware" else row.text)
        ids = [self.vocab.get(token, 1) for token in tokens[:self.max_len]]
        ids += [0] * (self.max_len - len(ids))
        return torch.tensor(ids), torch.tensor(LABEL_TO_ID[row.label])

def fit_lstm(train, validation, test, mode, output, epochs, seed):
    torch.manual_seed(seed)
    counts = Counter(token for value in train.text.tolist() for token in token_list(value))
    if mode == "target_aware":
        counts.update(token for value in train.target.tolist() for token in token_list(value))
    vocab = {"<pad>": 0, "<unk>": 1}
    vocab.update({word: i + 2 for i, (word, _) in enumerate(counts.most_common(30_000))})
    datasets = {name: LstmDataset(frame, mode, vocab) for name, frame in
                (("train", train), ("validation", validation), ("test", test))}
    loaders = {name: DataLoader(ds, batch_size=64, shuffle=name == "train")
               for name, ds in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LstmNet(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_f1, best_state, best_epoch = -1, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, labels in loaders["train"]:
            ids, labels = ids.to(device), labels.to(device)
            optimizer.zero_grad(); loss_fn(model(ids), labels).backward(); optimizer.step()
        val_true, val_pred, _ = predict_lstm(model, loaders["validation"], device)
        f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"{mode} epoch={epoch} validation_macro_f1={f1:.4f}")
    model.load_state_dict(best_state)
    y_true, y_pred, y_probabilities = predict_lstm(model, loaders["test"], device)
    output_dir = output / f"bilstm_{mode}"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "labels": list(LABELS),
                "max_len": 128, "mode": mode}, output_dir / "model.pt")
    return {**score_report(y_true, y_pred, y_probabilities), "best_epoch": best_epoch, "device": str(device)}

@torch.no_grad()
def predict_lstm(model, loader, device):
    model.eval(); actual, predicted, probabilities = [], [], []
    for ids, labels in loader:
        logits = model(ids.to(device))
        actual.extend(labels.tolist()); predicted.extend(logits.argmax(dim=1).cpu().tolist())
        probabilities.extend(logits.double().softmax(dim=1).cpu().tolist())
    return actual, predicted, probabilities

class BertDataset(Dataset):
    def __init__(self, frame, tokenizer, mode):
        self.frame, self.tokenizer, self.mode = frame, tokenizer, mode

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if self.mode == "target_aware":
            encoded = self.tokenizer(str(row.target), str(row.text), truncation=True,
                                     padding="max_length", max_length=128, return_tensors="pt")
        else:
            encoded = self.tokenizer(str(row.text), truncation=True, padding="max_length",
                                     max_length=128, return_tensors="pt")
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(LABEL_TO_ID[row.label])
        return item

def fit_bert(train, validation, test, mode, output, epochs, seed, model_name):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, id2label={i: label for i, label in enumerate(LABELS)},
        label2id=LABEL_TO_ID,
    )
    datasets = {name: BertDataset(frame, tokenizer, mode) for name, frame in
                (("train", train), ("validation", validation), ("test", test))}
    loaders = {name: DataLoader(ds, batch_size=16, shuffle=name == "train")
               for name, ds in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_f1, best_state, best_epoch = -1, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loaders["train"]:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(); loss = model(**batch).loss; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_true, val_pred, _ = predict_bert(model, loaders["validation"], device)
        f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"{mode} epoch={epoch} validation_macro_f1={f1:.4f}")
    model.load_state_dict(best_state)
    y_true, y_pred, y_probabilities = predict_bert(model, loaders["test"], device)
    output_dir = output / f"bert_{mode}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return {**score_report(y_true, y_pred, y_probabilities), "best_epoch": best_epoch,
            "device": str(device), "base_model": model_name}

@torch.no_grad()
def predict_bert(model, loader, device):
    model.eval(); actual, predicted, probabilities = [], [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch.pop("labels")
        logits = model(**batch).logits
        actual.extend(labels.cpu().tolist()); predicted.extend(logits.argmax(dim=1).cpu().tolist())
        probabilities.extend(logits.double().softmax(dim=1).cpu().tolist())
    return actual, predicted, probabilities

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("bilstm", "bert"), required=True)
    parser.add_argument(
        "--data", type=Path, default=Path("data/ranit_train.csv"),
        help="Labeled target-sentiment CSV (defaults to data/ranit_train.csv)",
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--label-scheme", choices=("three-class", "semeval-five-point"), default="three-class")
    args = parser.parse_args()
    frame = load_data(args.data, args.label_scheme)
    if "split" in frame and {"train", "test"}.issubset(set(frame.split.dropna().str.lower())):
        split = frame.split.str.lower()
        train_test, test = frame[split.isin({"train", "validation"})], frame[split == "test"]
        if train_test.empty or test.empty:
            raise ValueError("Provided split column must contain non-empty train and test rows")
    else:
        train_test, test = grouped_split(frame, args.seed)
    train, validation = split_validation(train_test, args.seed)
    results = {"model": args.model, "data": str(args.data), "seed": args.seed,
               "label_scheme": args.label_scheme,
               "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
               "runs": {}}
    for mode in ("tweet_only", "target_aware"):
        if args.model == "bilstm":
            results["runs"][mode] = fit_lstm(train, validation, test, mode, args.output,
                                              args.epochs, args.seed)
        else:
            results["runs"][mode] = fit_bert(train, validation, test, mode, args.output,
                                               args.epochs, args.seed, args.base_model)
    args.output.mkdir(parents=True, exist_ok=True)

    metric_name = "legacy_bilstm_metrics.json" if args.model == "bilstm" else "bert_metrics.json"
    (args.output / metric_name).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
