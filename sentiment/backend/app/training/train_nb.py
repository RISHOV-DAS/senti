import argparse
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline

from ..predictor import LABELS, clean_text

LABEL_MAP = {"0": "negative", "1": "neutral", "2": "positive"}
SEMEVAL_FIVE_POINT = {
    "-2": "negative", "-1": "negative", "0": "neutral", "1": "positive", "2": "positive",
    "highly negative": "negative", "highlynegative": "negative", "negative": "negative",
    "neutral": "neutral", "positive": "positive", "highly positive": "positive",
    "highlypositive": "positive",
}

def format_input(text: str, target: str, mode: str) -> str:
    return f"{target} [SEP] {text}" if mode == "target_aware" else text

def load_data(path: Path, label_scheme: str = "three-class") -> pd.DataFrame:
    df = pd.read_csv(path)

    if "target" not in df and "span" in df:
        df = df.rename(columns={"span": "target"})
    required = {"text", "target", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    df = df.dropna(subset=["text", "target", "label"]).copy()
    df["text"] = df["text"].astype(str).map(clean_text)
    df["target"] = df["target"].astype(str).str.strip()
    labels = df["label"].astype(str).str.strip().str.lower()
    if label_scheme == "semeval-five-point":
        df["label"] = labels.map(SEMEVAL_FIVE_POINT)
    else:
        df["label"] = labels.map(lambda x: LABEL_MAP.get(x, x))
    unsupported = df.loc[~df["label"].isin(LABELS), "label"].value_counts(dropna=False)
    if not unsupported.empty:
        summary = ", ".join(f"{label!r}: {count}" for label, count in unsupported.items())
        warnings.warn(
            f"Ignoring {int(unsupported.sum())} rows with labels outside the three-class "
            f"sentiment scheme ({summary}).",
            stacklevel=2,
        )
    df = df[(df.text != "") & (df.target != "") & df.label.isin(LABELS)]
    df = df.drop_duplicates(["text", "target", "label"])
    if df.label.nunique() < 2:
        raise ValueError("At least two sentiment classes are required")
    return df

def prepare_split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "split" in df and {"train", "test"}.issubset(set(df.split.dropna().str.lower())):
        split = df.split.str.lower()
        train, test = df[split.isin({"train", "validation"})], df[split == "test"]
        if train.empty or test.empty:
            raise ValueError("Provided split column must contain non-empty train and test rows")
        return train, test
    return train_test_split(df, test_size=0.2, random_state=seed, stratify=df.label)

def train(data: Path, output: Path, seed: int = 42, label_scheme: str = "three-class") -> dict:
    df = load_data(data, label_scheme)
    train, test = prepare_split(df, seed)
    output.mkdir(parents=True, exist_ok=True)
    has_official_split = "split" in df and {"train", "test"}.issubset(
        set(df.split.dropna().str.lower())
    )
    results = {
        "dataset": str(data), "seed": seed, "label_scheme": label_scheme,
        "classifier": "BernoulliNB", "features": "binary unigram and bigram presence",
        "train_rows": len(train), "test_rows": len(test),
        "label_counts": df.label.value_counts().to_dict(), "models": {},
        "warning": (
            "Uses the dataset-supplied held-out test split; it is not an official SemEval benchmark score."
            if has_official_split else
            "Exploratory stratified split; do not report as an official benchmark result."
        ),
    }
    for mode in ("tweet_only", "target_aware"):
        def encode(part: pd.DataFrame, input_mode: str = mode) -> list[str]:
            return [format_input(row.text, row.target, input_mode) for row in part.itertuples()]

        model = Pipeline([
            ("binary_counts", CountVectorizer(binary=True, ngram_range=(1, 2), min_df=1,
                                               max_features=100_000,
                                               token_pattern=r"(?u)\b\w+\b|[^\w\s]")),
            ("classifier", BernoulliNB(alpha=0.5)),
        ])
        model.fit(encode(train), train.label)
        actual = test.label.tolist()
        test_inputs = encode(test)
        probabilities = model.predict_proba(test_inputs)
        predicted = model.predict(test_inputs)
        report = classification_report(actual, predicted, labels=list(LABELS), output_dict=True,
                                       zero_division=0)
        results["models"][mode] = {
            "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(actual, predicted, labels=list(LABELS), average="macro", zero_division=0),
            "log_loss": log_loss(actual, probabilities, labels=model.classes_),
            "classification_report": report,
            "input": "target + [SEP] + text" if mode == "target_aware" else "text",
        }
        joblib.dump(model, output / f"bernoulli_nb_{mode}.joblib")
    (output / "nb_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output / "bernoulli_nb_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

def main() -> None:
    parser = argparse.ArgumentParser(description="Train matched tweet-only and target-aware BernoulliNB models")
    parser.add_argument("--data", type=Path, required=True, help="CSV with text,target,label[,split]")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-scheme", choices=("three-class", "semeval-five-point"), default="three-class")
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output, args.seed, args.label_scheme), indent=2))

if __name__ == "__main__":
    main()
