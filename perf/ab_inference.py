"""Paired A/B timing of the old and new inference code.

Alternates old and new on the same inputs in the same process, so
CPU frequency changes and background load affect both equally.

  old: model as trained (n_jobs=-1), predict() then predict_proba()
  new: run_inference() after prepare_for_serving() (n_jobs=1, one pass)

Usage: python perf/ab_inference.py [--model PATH] [--iterations N] [--json OUT]
"""

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from payloads import load_payloads

from sat_guard.api.main import prepare_for_serving, run_inference
from sat_guard.features.extraction import extract_segment_features
from sat_guard.models.persistence import load_model


def old_inference(artifact, features):
    cols = artifact["feature_columns"]
    X = pd.DataFrame([{n: features[n] for n in cols}], columns=cols)
    model = artifact["model"]
    prediction = int(model.predict(X)[0])
    probabilities = model.predict_proba(X)[0]
    return prediction, float(probabilities[list(model.classes_).index(1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/cadc0872_random_forest.joblib")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--json")
    args = ap.parse_args()

    old_art = load_model(args.model)
    new_art = prepare_for_serving(copy.deepcopy(old_art))
    feats = []
    for p in load_payloads(50):
        frame = pd.DataFrame(p["measurements"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        feats.append(extract_segment_features(frame))

    for f in feats[:10]:
        old_inference(old_art, f)
        run_inference(new_art, f)

    old_t, new_t, mismatches = [], [], 0
    for i in range(args.iterations):
        f = feats[i % len(feats)]
        t0 = time.perf_counter()
        a = old_inference(old_art, f)
        t1 = time.perf_counter()
        b = run_inference(new_art, f)
        t2 = time.perf_counter()
        old_t.append((t1 - t0) * 1000)
        new_t.append((t2 - t1) * 1000)
        if a[0] != b[0] or abs(a[1] - b[1]) > 1e-9:
            mismatches += 1

    def s(x):
        q = statistics.quantiles(x, n=100)
        return {"p50_ms": round(statistics.median(x), 2), "p95_ms": round(q[94], 2)}

    result = {
        "iterations": args.iterations,
        "old": s(old_t),
        "new": s(new_t),
        "speedup_p50": round(statistics.median(old_t) / statistics.median(new_t), 2),
        "prediction_mismatches": mismatches,
    }
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
