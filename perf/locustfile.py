"""Locust user for SAT-GUARD: mostly predictions, some health checks."""

import random
import sys
from pathlib import Path

from locust import HttpUser, constant, task

sys.path.insert(0, str(Path(__file__).resolve().parent))
from payloads import load_payloads

PAYLOADS = load_payloads(50)


class TelemetryClient(HttpUser):
    # Closed loop with no think time: each user sends its next
    # request as soon as the last one returns, which measures
    # the server's capacity rather than a fixed arrival rate.
    wait_time = constant(0)

    @task(9)
    def predict(self):
        with self.client.post(
            "/api/v1/predict",
            json=random.choice(PAYLOADS),
            name="POST /api/v1/predict",
            catch_response=True,
        ) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")

    @task(1)
    def health(self):
        self.client.get("/health", name="GET /health")
