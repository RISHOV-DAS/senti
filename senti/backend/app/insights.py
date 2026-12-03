import re
from collections import Counter
from itertools import pairwise

STOPWORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "each", "for", "from", "get", "got", "had",
    "has", "have", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "just", "like", "me", "more", "my", "no", "not", "of",
    "on", "one", "or", "our", "out", "over", "really", "she", "so", "some", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "up", "us", "was", "we", "were", "what", "when", "which",
    "who", "will", "with", "would", "you", "your",
}


def build_insights(target: str, predictions: list[dict], aggregate: dict) -> list[str]:
    total = len(predictions)
    if not total:
        return []
    score = aggregate["sentiment_score"]
    direction = aggregate["overall_sentiment"]
    headline = (
        f"Across {total} posts about {target}, sentiment is {direction} "
        f"({aggregate['positive_pct']:.1f}% positive, {aggregate['neutral_pct']:.1f}% neutral, "
        f"{aggregate['negative_pct']:.1f}% negative; score {score:+.2f})."
    )
    insights = [headline]
    target_tokens = set(re.findall(r"[a-z0-9]+", target.lower()))
    for label in ("positive", "negative"):
        words: Counter[str] = Counter()
        for prediction in predictions:
            if prediction["sentiment"] != label:
                continue
            tokens = [
                token for token in re.findall(r"[a-z][a-z0-9']{2,}", prediction["text"].lower())
                if token not in STOPWORDS and token not in target_tokens
            ]
            words.update(tokens)
            words.update(f"{left} {right}" for left, right in pairwise(tokens))
        themes = [term for term, _ in words.most_common(3)]
        if themes:
            insights.append(f"{label.capitalize()} posts most often mention: {', '.join(themes)}.")
    if len(predictions) < 20:
        insights.append("Treat the small result set as an early signal; it may not represent all X users.")
    return insights
