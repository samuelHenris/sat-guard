"""Train a stand-in model for CI performance checks.

The real model and the ESA dataset are not checked in. Latency of a
Random Forest depends on its size and shape (trees, depth, features),
not on what it learned, so this trains a forest with the same
settings as the real one (train_final_model) on features extracted
from synthetic segments. Its predictions mean nothing; its cost is
representative.

Usage: python perf/make_ci_model.py OUT.joblib
"""

import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from payloads import synthetic_payload

from sat_guard.features.extraction import extract_segment_features
from sat_guard.models.persistence import save_model, train_final_model


def main():
    out = sys.argv[1]
    rng = random.Random(42)
    rows = []
    for seed in range(500):
        p = synthetic_payload(rng.choice([150, 200, 250, 400, 600]), seed)
        anomalous = seed % 4 == 0
        if anomalous:  # inject a spike so the classes differ
            for m in p["measurements"][::25]:
                m["value"] += rng.uniform(2, 5)
        frame = pd.DataFrame(p["measurements"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        f = extract_segment_features(frame)
        f.update(anomaly=int(anomalous), train=1)
        rows.append(f)
    save_model(train_final_model(pd.DataFrame(rows)), out)
    print("saved stand-in model:", out)


if __name__ == "__main__":
    main()
