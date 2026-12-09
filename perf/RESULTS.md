# SAT-GUARD performance and reliability testing

What I measured, what I found, what I changed, and how CI now guards it.

All local numbers come from one laptop (8 cores, Python 3.14, Linux). The model is the real CADC0872 Random Forest (200 trees, depth 8), and the load uses 50 real OPS-SAT segments (174 to 595 measurements each). Raw results are in `perf/baselines/`.

## 1. Where does a prediction spend its time?

`perf/bench_predict.py` times each stage of `POST /api/v1/predict` in-process, before any change:

| Stage | p50 | Share |
|---|---:|---:|
| Request validation (Pydantic) | 0.5 ms | 1% |
| Build DataFrame | 1.5 ms | 3% |
| Feature extraction | 2.0 ms | 4% |
| **Model inference** | **50.6 ms** | **92%** |
| Total | 54.7 ms | |

Under load (`perf/run_load.py baseline`, 8 concurrent users, 45 s) the server handled **16 requests/s at a median of 480 ms**, and its process grew to **108 threads** on an 8-core machine.

## 2. Profiling: why is inference slow?

I recorded the server under load with py-spy (`py-spy record --idle`). Of the samples inside the predict endpoint, 94% were in inference, and most of that was not computing anything:

| Leaf frame | Share of predict time |
|---|---:|
| `joblib Parallel._retrieve` (waiting for worker threads) | 61% |
| `threading.Condition.wait` | 16% |
| `threading.Thread.join` | 4% |

**Root cause.** The model is trained with `n_jobs=-1` (use every core), and that setting was saved with it. At serving time, every request scores one row, but scikit-learn still starts a joblib thread pool across all 8 cores to do it, and the endpoint did this twice: once for `predict()` and once for `predict_proba()`. Starting and joining the threads cost more than scoring 200 trees.

## 3. The fix

In `src/sat_guard/api/main.py`:

1. `prepare_for_serving()` sets the loaded model to `n_jobs=1`. Requests already run concurrently in the server's thread pool and worker processes, so the model does not need its own threads. Training keeps `n_jobs=-1`, where it helps.
2. `run_inference()` runs the forest once. It calls `predict_proba()` and takes the label as the argmax, which is what scikit-learn's `predict()` does internally.

**Correctness.** `tests/test_inference.py` checks that the one-pass result equals the old `predict()` + `predict_proba()` result on 100 inputs. Probabilities can differ in the 16th digit, because threaded forests sum tree outputs in a non-fixed order; the test allows 1e-12. A second test checks that the API serves the model single-threaded.

## 4. Results

**Inference, paired A/B** (`perf/ab_inference.py`: old and new code alternate on the same inputs in one process, so CPU speed changes hit both equally; 400 iterations):

| | Old | New | Change |
|---|---:|---:|---:|
| p50 | 78.6 ms | 32.3 ms | 2.4x faster |
| p95 | 99.4 ms | 33.0 ms | 3.0x faster |
| Predictions that differ | | | 0 of 400 |

Absolute times on this laptop vary between runs (the same new code measured 11 to 32 ms at different times), so I compare old and new side by side rather than against numbers from another run.

**Under load** (1 worker, 8 users, 45 s, back-to-back runs):

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Throughput | 16.3 req/s | 33.1 req/s | +103% |
| p50 latency | 480 ms | 230 ms | -52% |
| p95 latency | 570 ms | 350 ms | -39% |
| p99 latency | 630 ms | 400 ms | -37% |
| Errors | 0 | 0 | |
| Server threads | 108 | 28 | -74% |

## 5. Stress test: where does one worker break down?

`perf/run_load.py stress`, users stepped up, 20 s per step, after the fix:

| Users | req/s | p50 | p95 | p99 | Errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 42.8 | 21 ms | 30 ms | 33 ms | 0 |
| 2 | 25.8 | 79 ms | 110 ms | 130 ms | 0 |
| 4 | 23.4 | 160 ms | 240 ms | 300 ms | 0 |
| 8 | 23.0 | 330 ms | 470 ms | 560 ms | 0 |
| 16 | 22.7 | 640 ms | 950 ms | 1000 ms | 0 |
| 32 | 22.0 | 1300 ms | 1900 ms | 2500 ms | 0 |
| 64 | 20.6 | 2500 ms | 5000 ms | 8800 ms | 0 |

Findings:

- **A single worker is fastest with one request at a time.** Throughput drops from 43 to about 23 req/s as soon as two requests run at once. Inference is CPU-bound Python, so concurrent requests in one process compete for the GIL and add switching overhead instead of using more cores. The capacity limit is the number of processes, not threads.
- **It degrades without failing.** No errors even at 64 users; latency grows in line with the queue (about users divided by throughput). For a real deployment, a latency budget would need a concurrency limit or more workers in front of it, not just "no errors".

**Scaling out.** With 4 uvicorn workers (`--workers 4`, 8 users), one run gave 115 req/s at p50 55 ms and p95 130 ms. A second run gave 76 req/s. Locust holds one keep-alive connection per user, and connections spread unevenly across workers, so multi-worker numbers vary between runs. Uvicorn reads the `WEB_CONCURRENCY` environment variable, so the container can set the worker count without code changes. Memory scales with workers (about 240 MB each, 986 MB for 4).

## 6. Endurance test

`perf/run_load.py endurance`, 4 users for 10 minutes, after the fix: 16,392 predictions, **0 errors**, p50 140 ms, p95 230 ms, p99 270 ms. Server memory went from 239.1 MB to 240.7 MB over the run and was flat for the last 5 minutes (timeline in `perf/baselines/endurance_after.json`), so there is no sign of a leak at this load.

## 7. Regression gate in CI

`.github/workflows/ci.yml` runs the tests, then a `performance` job:

1. `perf/make_ci_model.py` trains a stand-in model with the same forest settings as the real one (the real model and the dataset are not in the repository). Forest latency depends on its size and shape, not on what it learned.
2. `perf/bench_predict.py` benchmarks the predict path stage by stage.
3. `perf/run_load.py baseline` runs a 30-second, 4-user load test.
4. `perf/check_regression.py` fails the build if a result breaks `perf/budgets.json`.

**Why a ratio instead of a millisecond limit.** CI machines differ from laptops and from each other, so a fixed limit either fails at random or misses real regressions. The main gate compares the served inference step with one bare `predict_proba()` call on a single thread, measured in the same run. That ratio does not depend on machine speed. It is 1.04 after the fix (limit 1.5).

**Does the gate catch the original bug?** I put back `n_jobs=-1` and ran the gate: the ratio went to **2.51 and the check failed**. The absolute budget (p50 under 150 ms) passed at 40.7 ms, so a millisecond limit alone would have missed it.

The load test in CI checks for errors under concurrency and has a loose p95 limit (2 s). It is a smoke test, not a capacity measurement.

## How to run

```bash
pip install -e ".[dev,perf]"
python perf/bench_predict.py                       # stage-by-stage timing
python perf/ab_inference.py                        # old vs new inference, paired
python perf/run_load.py baseline --users 8 --duration 60
python perf/run_load.py stress --steps 1,2,4,8,16,32 --duration 20
python perf/run_load.py endurance --users 4 --duration 600
python perf/run_load.py baseline --workers 4       # several worker processes
py-spy record --idle -f speedscope -o profile.json -- python -m uvicorn sat_guard.api.main:app
```

## Limits of this work

- One laptop, so absolute numbers are indicative. The before/after comparisons are paired or back-to-back.
- The load is closed-loop (each user waits for its answer before sending the next request). That measures capacity; it does not model a fixed arrival rate.
- The CI model is a stand-in with the same forest settings, not the real model.
- Built with AI assistance (Claude Code).
