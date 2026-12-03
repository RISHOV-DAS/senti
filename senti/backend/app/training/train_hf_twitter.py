"""Download target-dependent Twitter examples from MSTDS and train BernoulliNB.

Only the original Dong et al. Twitter source is retained. The repository revision
is pinned so that reruns use the same upstream snapshot and official split.
"""

import argparse
import csv
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

from .train_nb import train

REPOSITORY = "rvv-karma/mstds-multi-source-target-dependent-sentiment"
REVISION = "234accf51425d1d5331998f14bdd57fbe5766426"
SOURCE = "dong2014_target_dependent_twitter"
FIELDS = ("text", "target", "label", "split")


def download_twitter_pairs(destination: Path) -> dict[str, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "test": 0}
    with destination.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for split in ("train", "test"):
            url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{split}.jsonl"
            request = Request(url, headers={"User-Agent": "context-sentiment-lab/0.1"})
            with urlopen(request, timeout=90) as response:
                for line in io.TextIOWrapper(response, encoding="utf-8"):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("source") != SOURCE:
                        continue
                    writer.writerow({
                        "text": row.get("text", ""), "target": row.get("target", ""),
                        "label": row.get("sentiment", ""), "split": split,
                    })
                    counts[split] += 1
    if not counts["train"] or not counts["test"]:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Expected non-empty official train and test splits; found {counts}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch the pinned MSTDS target-dependent Twitter source and train BernoulliNB"
    )
    parser.add_argument("--data", type=Path, default=Path("data/processed/mstds_twitter_target.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    counts = download_twitter_pairs(args.data)
    print(f"Downloaded {REPOSITORY}@{REVISION} source={SOURCE}: {counts}")
    result = train(args.data, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
