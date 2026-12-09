"""Request payloads for performance tests.

Uses real CADC0872 segments from data/raw/segments.csv when the
dataset is present, so the load matches real segment sizes.
Falls back to synthetic segments (for CI, where the dataset is
not checked in).
"""

import json
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

SEGMENTS_PATH = Path("data/raw/segments.csv")
CHANNEL = "CADC0872"


def _real_payloads(limit: int) -> list[dict]:
    import pandas as pd

    df = pd.read_csv(SEGMENTS_PATH)
    df = df[df["channel"] == CHANNEL].sort_values(["segment", "timestamp"])
    payloads = []
    for _, group in df.groupby("segment"):
        if len(group) < 8:
            continue
        payloads.append({
            "channel": CHANNEL,
            "measurements": [
                {
                    "timestamp": pd.Timestamp(t).isoformat(),
                    "value": float(v),
                    "sampling": float(s),
                }
                for t, v, s in zip(group["timestamp"], group["value"], group["sampling"])
            ],
        })
        if len(payloads) >= limit:
            break
    return payloads


def synthetic_payload(n: int, seed: int) -> dict:
    rng = random.Random(seed)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    return {
        "channel": CHANNEL,
        "measurements": [
            {
                "timestamp": (start + timedelta(seconds=5 * i)).isoformat(),
                "value": math.sin(i / 10) + rng.gauss(0, 0.1),
                "sampling": 5.0,
            }
            for i in range(n)
        ],
    }


def load_payloads(limit: int = 50) -> list[dict]:
    if SEGMENTS_PATH.is_file():
        return _real_payloads(limit)
    return [synthetic_payload(n, seed) for seed, n in enumerate([60, 120, 250, 500] * (limit // 4))]


if __name__ == "__main__":
    ps = load_payloads()
    sizes = sorted(len(p["measurements"]) for p in ps)
    print(json.dumps({"count": len(ps), "min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]}))
