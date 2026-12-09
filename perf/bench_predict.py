"""In-process micro-benchmark of the /api/v1/predict path.

Times each stage separately (request validation, DataFrame build,
feature extraction, model inference) so a regression points at
the stage that caused it. Runs without a network or a server, so
results are far more stable than a load test.

Usage: python perf/bench_predict.py [--model PATH] [--iterations N] [--json OUT]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from payloads import load_payloads

from sat_guard.api.main import prepare_for_serving, run_inference
from sat_guard.api.schemas import PredictionRequest
from sat_guard.features.extraction import extract_segment_features
from sat_guard.models.persistence import load_model


def pct(samples, q):
    s = sorted(samples)
    return s[min(len(s) - 1, round(q / 100 * (len(s) - 1)))]


def summary(samples_s):
    ms = [x * 1000 for x in samples_s]
    return {
        "p50_ms": round(pct(ms, 50), 3),
        "p95_ms": round(pct(ms, 95), 3),
        "p99_ms": round(pct(ms, 99), 3),
        "mean_ms": round(statistics.mean(ms), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/cadc0872_random_forest.joblib")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--json")
    args = ap.parse_args()

    # Load exactly as the server does, so serving-config regressions show up.
    artifact = prepare_for_serving(load_model(args.model))

    # Reference: one bare predict_proba call on a single thread. The
    # served inference step should cost about the same; the ratio
    # between them does not depend on how fast the machine is.
    import copy
    reference_model = copy.deepcopy(artifact["model"]).set_params(n_jobs=1)
    payloads = load_payloads(50)
    stages = {"validate": [], "dataframe": [], "features": [], "inference": [], "total": [], "reference_forest": []}

    # Warm-up so first-call costs (imports, caches) are not measured.
    for p in payloads[:10]:
        req = PredictionRequest.model_validate(p)
        frame = pd.DataFrame([m.model_dump() for m in req.measurements])
        run_inference(artifact, extract_segment_features(frame))

    for i in range(args.iterations):
        p = payloads[i % len(payloads)]
        t0 = time.perf_counter()
        req = PredictionRequest.model_validate(p)
        t1 = time.perf_counter()
        frame = pd.DataFrame([m.model_dump() for m in req.measurements])
        t2 = time.perf_counter()
        feats = extract_segment_features(frame)
        t3 = time.perf_counter()
        run_inference(artifact, feats)
        t4 = time.perf_counter()
        stages["validate"].append(t1 - t0)
        stages["dataframe"].append(t2 - t1)
        stages["features"].append(t3 - t2)
        stages["inference"].append(t4 - t3)
        stages["total"].append(t4 - t0)
        X = pd.DataFrame([[feats[c] for c in artifact["feature_columns"]]], columns=artifact["feature_columns"])
        t5 = time.perf_counter()
        reference_model.predict_proba(X)
        stages["reference_forest"].append(time.perf_counter() - t5)

    result = {name: summary(v) for name, v in stages.items()}
    result["inference_to_reference_ratio"] = round(
        result["inference"]["p50_ms"] / result["reference_forest"]["p50_ms"], 2
    )
    result["iterations"] = args.iterations
    result["model_n_jobs"] = getattr(artifact["model"], "n_jobs", None)
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
