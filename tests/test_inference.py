import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from sat_guard.api.main import run_inference


def _artifact(n_jobs=-1):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
    y = (X["a"] + rng.normal(scale=0.5, size=200) > 0).astype(int)
    model = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=0, n_jobs=n_jobs).fit(X, y)
    return {"model": model, "feature_columns": ["a", "b", "c"]}, X


def test_single_pass_matches_predict_and_predict_proba():
    """The one-pass inference must give the same answer as the old two-call version."""
    artifact, X = _artifact()
    model = artifact["model"]
    for _, row in X.iloc[:100].iterrows():
        features = row.to_dict()
        prediction, probability = run_inference(artifact, features)
        frame = pd.DataFrame([features], columns=artifact["feature_columns"])
        assert prediction == int(model.predict(frame)[0])
        # Threaded forests add tree outputs in a non-fixed order, so the
        # last bit of the float can differ; the value is the same.
        expected = float(model.predict_proba(frame)[0][list(model.classes_).index(1)])
        assert probability == pytest.approx(expected, rel=1e-12)


def test_api_serves_model_single_threaded(monkeypatch):
    from fastapi.testclient import TestClient

    import sat_guard.api.main as api_module

    artifact, _ = _artifact(n_jobs=-1)
    artifact.update(model_version="test", channel="CADC0872")
    monkeypatch.setattr(api_module, "load_model", lambda path: artifact)
    monkeypatch.setattr(api_module.Path, "is_file", lambda self: True)

    with TestClient(api_module.app):
        assert artifact["model"].n_jobs == 1
