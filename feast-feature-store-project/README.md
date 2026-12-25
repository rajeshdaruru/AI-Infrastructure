# Feast Feature Store

A small feature-store project. It covers the whole flow without going deep: define features once, then use them two ways. The **offline store** serves them for training, with point-in-time-correct joins. The **online store** serves them at low latency for inference. The goal is a working toy model backed by Feast and enough hands-on detail to talk concretely about online and offline feature serving.

Builds on [GPU Training Fundamentals](../README.md#gpu-training-fundamentals). That section trained models on static datasets. This one asks where a production model's input features come from, and how training and serving get the *same* values.

Budget: about 1–2 weekends, $0. Everything runs on a laptop: file-based offline store, SQLite online store, and optionally Redis in Docker.

## Tasks (in this order)

| # | Task | Where it runs | Time | Cost | Status |
|---|------|---------------|------|------|--------|
| 1 | [Install Feast and work through the quickstart](task1-quickstart/) | Laptop | 2–3 h | $0 | ⬜ |
| 2 | [Build a small feature store backing a toy model](task2-toy-model/) | Laptop (+ Docker for Redis, optional) | 6–8 h | $0 | ⬜ |
| 3 | Document the mini-project briefly, in its own repo | Writing | 1–2 h | $0 | ⬜ |

Why this order: the quickstart shows Feast's objects and commands on a dataset someone else built. The toy model makes you design entities, feature views and timestamps yourself, which is where the real lessons are. The write-up is short because the code and this README carry most of it.

## Key concepts

| Concept | What it is | Quickstart example |
|---------|------------|--------------------|
| Entity | The key features are attached to | `driver` (join key `driver_id`) |
| Data source | Where raw feature values live, with an event timestamp column | `driver_stats.parquet` |
| Feature view | A named group of features from one source, for one entity, with a TTL | `driver_hourly_stats` |
| On-demand feature view | Features computed at request time from other features plus request data | `transformed_conv_rate` |
| Feature service | A versioned bundle of features one model uses | `driver_activity_v1` |
| Offline store | Historical values, used to build training sets | Parquet files (via Dask) |
| Online store | Latest value per entity, used for low-latency inference | SQLite `online_store.db` |
| Registry | The catalog of all definitions, written by `feast apply` | `data/registry.db` |
| Materialization | Copying the latest values from the offline store to the online store | `feast materialize-incremental` |
| Point-in-time join | For each training row, take the feature value as of that row's timestamp, never a later one | `get_historical_features(entity_df, ...)` |

## Task 1: Feast quickstart

Follow the official [Feast quickstart](https://docs.feast.dev/getting-started/quickstart).

```bash
# Feast lags new Python releases: use a supported version (3.11/3.12), not the system 3.14
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install feast

feast init my_project          # scaffolds a demo repo with sample driver data
cd my_project/feature_repo
feast apply                    # registers entities/feature views in the registry
feast materialize-incremental $(date -u +"%Y-%m-%dT%H:%M:%S")   # offline -> online
python test_workflow.py        # historical + online retrieval end to end
feast ui                       # browse the registry in a web UI
```

Things to do, and to note in `task1-quickstart/NOTES.md`:
- [ ] Read `feature_store.yaml` and say which offline store, online store and registry it uses.
- [ ] Read `example_repo.py` and map each object to the concepts table above.
- [ ] Run `get_historical_features` with an `entity_df` that has timestamps. Change one timestamp and see the joined value change. That is the point-in-time join.
- [ ] Run `get_online_features` before and after `materialize`. Before, it returns nulls.
- [ ] Open `online_store.db` with `sqlite3` and look at what's actually stored (latest value per entity only).
- [ ] Try `feast serve` and query the HTTP feature server with `curl`.

## Task 2: Toy model with online and offline features

**Toy problem: card-transaction fraud on synthetic data.** It's small, needs no GPU, and naturally has both kinds of features. Slow-changing aggregates come from batch jobs. Fresh signals have to be fresh at request time.

| Feature | Kind | How it's computed | Store |
|---------|------|-------------------|-------|
| `txn_count_7d`, `avg_amount_7d` | Batch | Pandas job over the transaction log, written to Parquet | Offline, materialized to online |
| `account_age_days`, `home_country` | Batch (slow-changing) | Generated user table | Offline, materialized to online |
| `last_txn_amount`, `txn_count_1h` | Near-real-time | Pushed via a `PushSource` (simulates a stream) | Online (and offline via `push(to=ONLINE_AND_OFFLINE)`) |
| `amount_vs_avg_ratio` | On-demand | `request.amount / avg_amount_7d` at request time | Computed at request time |

Steps:
1. **Generate data** (`generate_data.py`): about 1k users and 100k transactions over 60 days with timestamps, and about 2% fraud with a learnable pattern (e.g. large amounts far above the user's average, bursts of transactions).
2. **Define the feature repo** (`feature_repo/`): entity `user`, two batch feature views, one push-backed feature view, one on-demand feature view, and a feature service `fraud_model_v1`.
3. **Build the training set** with `get_historical_features(entity_df=labeled_txns, features=store.get_feature_service("fraud_model_v1"))`.
4. **Leakage demo:** also build the training set with a naive "latest value" join and compare offline vs held-out metrics. The naive version should look too good. This is the main thing to talk about in interviews.
5. **Train** a scikit-learn or LightGBM model and log the metrics (MLflow optional, as in earlier sections).
6. **Materialize** to the online store, then **push** a few fresh events and see the online values update without re-materializing.
7. **Serve** with a small FastAPI `/predict` endpoint. It takes `user_id` + `amount`, calls `get_online_features` with the *same* feature service, and returns a fraud score. Measure p50/p99 lookup latency.
8. **Optional:** switch the online store from SQLite to Redis (`docker run -p 6379:6379 redis`), change only `feature_store.yaml`, and compare latency.

Record in `task2-toy-model/README.md`: model metrics (point-in-time vs naive join), online lookup latency (SQLite vs Redis), and one paragraph on how the same feature service guarantees training/serving consistency.

## Task 3: Write-up

Keep it short. One page that someone could read in 3 minutes:
- What it is, with an architecture sketch: data → offline store → training. Offline → materialize → online store → `/predict`. Events → push → online store.
- How to run it (the commands, copy-pasteable).
- Results: the two small tables from Task 2.
- What I'd change for production: a real offline store (BigQuery/Snowflake/Redshift), Redis/DynamoDB online, scheduled materialization (Airflow), a registry in SQL or S3, stream ingestion from Kafka.

The task says "in its own repo". Build it here first, then move it out with `git subtree split` if a standalone repo is wanted, and link it from this README.

## Troubleshooting

Common problems to expect. Replace these with the real ones as they come up.

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `pip install feast` fails building wheels | Python version newer than Feast supports | Use a 3.11/3.12 venv |
| Online features all `None` | Never materialized, or the materialize window doesn't cover the data's timestamps | Run `feast materialize <start> <end>` over the data's date range |
| Online features `None` for some entities only | Value older than the feature view's `ttl` | Increase `ttl` or regenerate recent data |
| Historical features `NaN` for early rows | No feature value existed before that row's timestamp (correct behaviour) | Drop or impute. Don't "fix" it with a future value |
| Changes to `example_repo.py` not visible | Registry is stale | Rerun `feast apply` |
| Timezone-related mismatches | Naive vs UTC-aware timestamps in the parquet or `entity_df` | Make all timestamps UTC-aware |

## Questions

- [ ] What problem does a feature store solve? When is it overkill?
- [ ] Offline vs online store: what does each hold, and why are they different databases?
- [ ] What is a point-in-time join, and what goes wrong without one?
- [ ] What is training/serving skew, and how does a feature store reduce it?
- [ ] How do batch, streaming (push) and on-demand features differ? Give one example of each from the toy model.
- [ ] What does materialization do, and how would you schedule it in production?
- [ ] What does a feature view's TTL control?
- [ ] Your fraud model needs a "transactions in the last 5 minutes" feature. Design the pipeline.
- [ ] Feast vs a managed feature store (Tecton, Databricks, SageMaker, Vertex): what's the trade-off?

## Checklist

- [ ] Task 1: quickstart runs end to end, NOTES.md maps each object to a concept
- [ ] Task 2: training set built with a point-in-time join, leakage demo shows the gap
- [ ] Task 2: `/predict` serves from the online store, latency measured, push updates visible
- [ ] Task 3: one-page write-up with run commands and results
- [ ] All questions answered out loud once

## Sources

- [Feast docs](https://docs.feast.dev/)
- [Feast quickstart](https://docs.feast.dev/getting-started/quickstart)
- [Feast concepts: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- [Feast GitHub](https://github.com/feast-dev/feast)
