import pickle

import numpy as np
import pytest
import torch

from backend.app.training.td_bilstm import (
    Example,
    TDBiLSTM,
    TDBiLSTMPredictor,
    grouped_train_validation,
    load_csv,
    load_embedding_matrix,
    load_raw,
    split_around_target,
    tokenize,
)

def test_twitter_tokenizer_and_target_matching():
    tokens = tokenize("See https://example.com #PhoneCamera @Alice!!!")
    assert "<url>" in tokens
    assert "@alice" in tokens
    assert "#phone" in tokens
    assert "!" in tokens

    left, right, found = split_around_target("Great camera, but CAMERA is blurry", "camera")
    assert found
    assert left[-1] == "camera"
    assert right[0] == "camera"

def test_target_matching_handles_multiword_and_missing_targets():
    left, right, found = split_around_target("I like New York today", "new york")
    assert found
    assert left[-2:] == ["new", "york"]
    assert right[:2] == ["new", "york"]

    left, right, found = split_around_target("Nothing about cameras here", "battery")
    assert not found
    assert left == right
    assert left

def test_grouped_split_keeps_annotations_for_same_tweet_together():
    rows = [
        Example(f"tweet {index // 2}", f"target {index}", index % 3)
        for index in range(30)
    ]
    train, validation = grouped_train_validation(rows, seed=9, validation_fraction=0.25)
    assert {row.tweet for row in train}.isdisjoint({row.tweet for row in validation})

def test_dong_raw_format_maps_three_labels(tmp_path):
    path = tmp_path / "small.raw"
    path.write_text("I like $T$\nCamera\n1\nI hate $T$\nBattery\n-1\nFine $T$\nScreen\n0\n",
                    encoding="utf-8")
    rows = load_raw(path)
    assert [row.label for row in rows] == [2, 0, 1]
    assert rows[0].tweet == "I like Camera"

def test_csv_aliases_and_conflict_exclusion(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text(
        'tweet,target,label\n"Nice camera",camera,positive\n"Bad battery",battery,negative\n'
        '"Mixed",screen,conflict\n', encoding="utf-8",
    )
    rows = load_csv(path)
    assert [(row.target, row.label) for row in rows] == [("camera", 2), ("battery", 0)]

    path.write_text('text,span,label,ordinal\n"Good screen",screen,positive,0\n',
                    encoding="utf-8")
    rows = load_csv(path)
    assert rows[0].tweet == "Good screen"
    assert rows[0].target == "screen"

def test_embedding_cache_loads_vectors_and_invalidates_by_vocab(tmp_path):
    glove = tmp_path / "tiny.pkl"
    with glove.open("wb") as output:
        pickle.dump({"good": np.ones(4, dtype=np.float32)}, output)
    cache = tmp_path / "glove_cache.pt"
    vocab = {"<pad>": 0, "<unk>": 1, "good": 2, "unknown": 3}
    matrix, stats = load_embedding_matrix(vocab, glove, cache, embedding_dim=4, seed=1)
    assert torch.equal(matrix[0], torch.zeros(4))
    assert torch.equal(matrix[2], torch.ones(4))
    assert stats["vectors_found"] == 1
    _, cached_stats = load_embedding_matrix(vocab, glove, cache, embedding_dim=4, seed=1)
    assert cached_stats["cache_hit"]

    changed_vocab = {**vocab, "new": 4}
    _, invalidated_stats = load_embedding_matrix(
        changed_vocab, glove, cache, embedding_dim=4, seed=1,
    )
    assert not invalidated_stats["cache_hit"]

def test_embedding_missing_file_warns_and_uses_random_rows(tmp_path):
    vocab = {"<pad>": 0, "<unk>": 1, "word": 2}
    missing = tmp_path / "not-present.txt"
    with pytest.warns(UserWarning, match="GloVe file was not found"):
        matrix, stats = load_embedding_matrix(
            vocab, missing, tmp_path / "cache.pt", embedding_dim=5,
        )
    assert stats["random_fallback"]
    assert torch.equal(matrix[0], torch.zeros(5))
    assert torch.all(matrix[2].abs() <= 0.25)

def test_checkpoint_reload_supports_inference(tmp_path):
    vocab = {"<pad>": 0, "<unk>": 1, "good": 2, "camera": 3}
    model = TDBiLSTM(torch.randn(4, 6), hidden_dim=3, dropout=0.0)
    checkpoint = tmp_path / "best_td_bilstm.pt"
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "labels":
                ["negative", "neutral", "positive"], "config": {
                    "embedding_dim": 6, "hidden_dim": 3, "dropout": 0.0,
                    "freeze_embeddings": True, "max_sequence_length": 20,
                }}, checkpoint)
    predictor = TDBiLSTMPredictor(checkpoint, device=torch.device("cpu"))
    result = predictor.predict("Good camera", "camera")
    assert result["sentiment"] in {"negative", "neutral", "positive"}
    assert set(result["probabilities"]) == {"negative", "neutral", "positive"}
    assert result["target_found"] is True

def test_model_packs_left_and_right_sequences():
    model = TDBiLSTM(torch.randn(8, 6), hidden_dim=3, dropout=0.0)
    left = torch.tensor([[2, 3, 0], [4, 5, 6]])
    right = torch.tensor([[2, 0], [5, 6]])
    logits = model(left, torch.tensor([2, 3]), right, torch.tensor([1, 2]))
    assert logits.shape == (2, 3)
