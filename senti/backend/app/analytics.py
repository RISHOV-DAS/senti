from collections import Counter

LABELS = ("positive", "neutral", "negative")


def aggregate(predictions: list[dict]) -> dict:
    counts = Counter(result["sentiment"] for result in predictions)
    total = len(predictions)
    percentages = {label: (counts[label] / total * 100 if total else 0.0) for label in LABELS}
    score = (counts["positive"] - counts["negative"]) / total if total else 0.0
    if counts["positive"] == counts["negative"]:
        overall = "neutral"
    else:
        overall = "positive" if counts["positive"] > counts["negative"] else "negative"
        # Avoid overclaiming when neutral is the largest group.
        if counts["neutral"] > max(counts["positive"], counts["negative"]):
            overall = "neutral"
    return {
        "positive": counts["positive"], "neutral": counts["neutral"], "negative": counts["negative"],
        "positive_pct": round(percentages["positive"], 1),
        "neutral_pct": round(percentages["neutral"], 1),
        "negative_pct": round(percentages["negative"], 1),
        "sentiment_score": round(score, 3), "overall_sentiment": overall,
    }
