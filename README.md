# Toronto Ride-Hailing Demand Forecasting — DTI 6302

End-to-end machine learning operations (MLOps) project for one-day-ahead forecasting of city-wide completed ride-hailing trips in Toronto. The system integrates data validation, availability-aware feature engineering, TensorFlow/Keras experiments, automated model selection, versioned artifacts, batch inference, monitoring, and automated quality checks.

## 1. Project status and main findings

The submitted project includes the official Toronto CSV snapshot, saved models and experiment records for both reporting-delay scenarios, generated prediction and monitoring evidence, and a local interactive demonstration. The supplied manifests record Python 3.11.18, Keras 3.15.1 and the TensorFlow backend for both official-data training runs.

- 0-day delay: MLP Enhanced achieved the lowest validation MAE, approximately 27.08% below the Seasonal Naive baseline.
- 180-day delay: Seasonal Naive achieved the lowest validation MAE and was selected for inference instead of either neural network.
- Both saved leakage demonstrations report PASS. The monitoring demonstrations record feature-drift alerts and rejection of invalid negative trip counts.
- Local testing previously reported 21 passing tests. The GitHub Actions workflow is included; a successful hosted CI run and repository access must be confirmed separately.
- Experiment tracking uses the implemented local JSON/CSV/artifact store. Optional MLflow integration is available but was not used for the reported runs.

The results support evidence-based model selection rather than assuming a complex model is always preferable. The two scenarios have different feature availability, sample coverage and evaluation periods; the difference in their scores is not a controlled estimate of the effect of reporting delay alone.

## 2. Problem and dataset

Business problem: estimate daily city-wide ride-hailing activity to support transport demand analysis and planning. Potential users include transport analysts, municipal planners and researchers. The system predicts aggregate daily completed trips, not individual requests, unmet demand or neighbourhood/hour-level demand.

ML task:supervised regression, one forecast per calendar day, issued at the end of the preceding day. The primary model metric is mean absolute error (MAE) in trips per day; operational objectives include reproducible batch predictions, rejection of invalid inputs, monitoring of prediction latency and detection of injected drift.

Source: [City of Toronto — Private Transportation Companies Summary and Trip Data](https://open.toronto.ca/dataset/private-transportation-companies-summary-and-trip-data/), Open Government Licence – Toronto. See the source page for its documentation and usage terms.

| Item | Submitted snapshot |
| --- | --- |
| File | `data/summary_stats.csv` |
| Observation period | 2018-01-01 to 2026-07-31 |
| Observed daily records | 3,131 |
| Calendar days | 3,134 |
| Missing dates | 2025-05-26, 2025-05-27, 2025-05-28 |
| Missing fraction | 0.0957% |
| Date column | `dt` |
| Target column | `reported_trips_started` (completed trips grouped by start date) |

Only the date and target columns are used to construct inputs. The project uses aggregate counts rather than individual passenger records. The source reports a publication lag of approximately three to four months; the 180-day experiment is a deliberately conservative simulation, not an official fixed release schedule.

### Data quality policy

`src/core.py` validates required columns, date parsing, unique dates, finite counts, and nonnegative integer trip counts. Training, inference and monitoring allow up to 1% missing calendar dates. Reindexing preserves missing observations as NaN, and incomplete feature/label windows are excluded. No interpolation or forward/backward filling is performed. The raw CSV is not altered. The true target label is not required for future prediction; the prediction still requires the complete feature window enforced by the shared feature builder. Missing labels are excluded from supervised training and evaluation.

The 1% threshold is a project design choice, not a City of Toronto standard. The inference implementation validates the supplied snapshot before truncating historical data, so an invalid row anywhere in that snapshot can block inference.

## 3. System architecture

```mermaid
flowchart TD
    A[Official daily CSV] --> B[Data validation and daily reindexing]
    B --> C[Availability-aware features]
    C --> D[Chronological splits and label embargoes]
    D --> E[Train-only scaling and Keras training]
    E --> F[Baseline and two MLP experiment records]
    F --> G[Validation MAE model selection]
    G --> H[Held-out test and slice evaluation]
    G --> I[Versioned model artifacts and metadata]
    J[Historical CSV and target dates] --> K[Batch inference and availability cutoff]
    I --> K
    C -. Shared feature logic .-> K
    K --> L[Prediction CSV and feature/latency records]
    L --> M[Monitoring and alert JSON]
    J --> M
    H --> N[HTML dashboard and local demo]
    M --> N
    O[pytest and CI workflow] -. Quality gates .-> B
    O -. Smoke test .-> K
```

See `docs/ARCHITECTURE.md` for the architecture and prediction contract. The local CLI and browser demonstration use the same underlying training, prediction and monitoring modules. The system does not require a cloud account, database or Docker deployment.

## 4. Installation and quick start

Run all commands from the project root (the folder containing this README, `src/`, `data/` and `artifacts/`). Python 3.11 is recommended. For Windows Anaconda Prompt:

```cmd
conda create -n toronto_mlops python=3.11 -y
conda activate toronto_mlops
set KERAS_BACKEND=tensorflow
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import tensorflow as tf; import keras; print(tf.__version__, keras.__version__, keras.backend.backend())"
```

If `toronto_mlops` already exists, activate it and skip environment creation. The requirements pin TensorFlow 2.18.1 and specify compatible dependency ranges. Exact hardware and dependency differences can affect neural training results.

For a Unix shell, an alternative is `python3.11 -m venv .venv`, `source .venv/bin/activate`, and `export KERAS_BACKEND=tensorflow`, followed by the pip installation commands above.

### Launch the interactive demo using the supplied models

cmd
python -m src.live_demo --port 8899


Open http://127.0.0.1:8899/ in Chrome or Edge after the server starts. Keep the terminal open. Stop the server with `Ctrl+C`. The default port is 8765; choose another unused port if binding fails. The server binds to localhost only and is a demonstration client, not a hardened public service.

No retraining or data download is necessary for the supplied artifacts. The dashboard loads saved experiment results and executes validation, inference, leakage and monitoring operations through Python. Fresh evidence is written under `outputs/live_demo/`.

If the browser is unavailable, use the CLI commands in Section 7 and the supplied static dashboards as a fallback.

### Obtain data if the CSV is missing

cmd
python -m src.download


If automatic discovery fails, download the `summary_stats` CSV manually from the City of Toronto source page and save it as `data/summary_stats.csv`. Preserve the submitted snapshot to reproduce the reported results. A newer snapshot changes the data hash and may require retraining; the live demo checks the saved dataset and artifact identities.

## 5. Data availability, features and leakage prevention

Let `t` be the target date and `D` the assumed reporting delay in days. The prediction is issued at the end of `t-1`. An observation from date `d` can be used only if `d+D <= t-1`. Both scenarios have a one-day forecast horizon.

| Feature | 0-day | 180-day |
| --- | --- | --- |
| Recent lag | t-1 | t-181 |
| Seasonal lag | t-7 | t-364 (52 weeks) |
| Rolling 7 and 14 | End at t-1 | End at t-181 |
| Calendar features | Target-day weekday and annual sine/cosine encodings | Same |

The shared feature builder applies `shift()` before `rolling()`. Inference independently truncates the observation series at the availability cutoff before constructing the target row. The target's actual count is not required during inference. Input and target standardization parameters are fitted on training samples only.

### Chronological splits

| Scenario | Training | Validation | Test |
| --- | --- | --- | --- |
| 0-day | 2018-01-15 to 2023-12-26 (2,172) | 2023-12-27 to 2025-04-04 (465) | 2025-04-05 to 2026-07-31 (466) |
| 180-day | 2018-12-31 to 2023-10-08 (1,743) | 2024-04-06 to 2024-11-23 (232) | 2025-05-23 to 2026-07-31 (413) |

An initial chronological 70/15/15 split is applied to eligible supervised rows. For the delayed scenario, training labels must be available before the first validation issue date, and validation labels before the first test issue date. The two 180-day embargoes exclude 360 target rows from the split, without deleting their raw observations. Validation is retrospective tuning (including early stopping), not a claim that the final validation-tuned weights existed at the first validation date. Independent evaluation occurs on the test set after the simulated model-ready date (2025-04-04 or 2025-05-22).

The submitted CSV is a later snapshot, not an archive of historical release vintages. These controls address simulated temporal availability and do not establish that every historical revision was available in real time.

## 6. Training and experiment results

| Candidate | Input features | Model architecture |
| --- | --- | --- |
| Seasonal Naive | Seasonal lag | Direct historical-count rule; no learned weights |
| MLP Basic | Two lags + four calendar features | Dense 32 (ReLU), linear output |
| MLP Enhanced | Basic + Rolling 7 and Rolling 14 | Dense 64 and 32 (ReLU), linear output |

The neural models use Adam, MSE loss, a maximum of 60 epochs, batch size 32, seed 42, no shuffling and early stopping on validation MAE (patience 8, best weights restored). The final model is selected using the lowest validation MAE in original trip units; test metrics are calculated only for the selected model. MAE is interpretable and less sensitive to extreme errors than squared-error metrics. RMSE emphasizes larger errors; WAPE is total absolute error divided by total absolute actual demand.

### Reproduce training (optional; use new directories)

The original run directories are `artifacts/historical/` and `artifacts/delayed/`. They already contain the trained artifacts. To reproduce training without overwriting them:

```cmd
python -m src.train --data data/summary_stats.csv --kind official --output artifacts/repro_historical --delay 0
python -m src.train --data data/summary_stats.csv --kind official --output artifacts/repro_delayed --delay 180
```

Choose another empty output directory on subsequent runs. The CLI delay argument and top-level `delay_days` in the manifest identify the effective scenario; the nested configuration includes the default delay setting. New runs produce new version identifiers, and exact neural metrics may differ across environments.

### Recorded official-data results

| Validation MAE (trips/day) | 0-day | 180-day |
| --- | ---: | ---: |
| Seasonal Naive | 13,699.32 | **33,475.10** |
| MLP Basic | 10,761.51 | 57,933.63 |
| MLP Enhanced | **9,989.58** | 64,700.32 |

| Selected model: held-out test | 0-day | 180-day |
| --- | ---: | ---: |
| Selected model | MLP Enhanced | Seasonal Naive |
| MAE | 14,517.33 | 32,079.29 |
| RMSE | 19,754.26 | 35,385.10 |
| WAPE | 5.71% | 12.53% |
| Weekday MAE | 15,733.65 | 33,027.30 |
| Weekend MAE | 11,503.77 | 29,737.14 |
| Version | `65485c30422e` | `63d40086223c` |

The enhanced architecture and extra rolling features changed together; the experiments do not isolate their individual effects. Test results for the unselected candidates were not reported. WAPE is not a classification accuracy score.

### Tracking and versioning

Each scenario contains `manifest.json`, `selection.json`, per-candidate JSON, both `.keras` model files, `test_predictions.csv` and `artifact_hashes.json`. These preserve parameters, training histories, preprocessing statistics, validation scores, selected test results, split dates, data-quality results, code and data hashes, and model version identifiers.

Both recorded dataset hashes match the supplied `data/summary_stats.csv` (SHA-256 `fde9fce423bdf66f25d9b8ed8e32bb0c07c5609f9d5a289a7893541dda013da7`). The listed artifact and recorded training-source hashes also match the supplied files. These checks detect accidental file changes, not malicious modification or proof of experimental validity.

Optional MLflow usage (separate from the recorded official runs):

cmd
python -m pip install -r requirements-mlflow.txt
python -m src.train --data data/summary_stats.csv --kind official --output artifacts/mlflow_historical --delay 0 --mlflow
mlflow ui --backend-store-uri ./mlruns


## 7. Deployment and demonstration

The deployment pattern is batch inference using a frozen selected model and saved preprocessing metadata. Inference does not update weights or retrain the model.

### Single prediction and batch prediction

cmd
python -m src.predict --data data/summary_stats.csv --artifact artifacts/historical --date 2025-04-05 --output outputs/review_single.csv
python -m src.predict --data data/summary_stats.csv --artifact artifacts/historical --start 2025-04-05 --end 2025-04-25 --output outputs/review_batch.csv
python -m src.predict --data data/summary_stats.csv --artifact artifacts/delayed --date 2025-06-04 --output outputs/review_delayed_single.csv

The previous demonstrations recorded approximately 270,258.031 trips for 2025-04-05 (0-day) and 189,990 trips for 2025-06-04 (180-day). Each date in a batch has its own historical availability cutoff. The 21-day demonstration is a sequence of one-day-ahead historical forecasts, not one forecast issued for the next 21 days.

Input contract: CSV with `dt` and `reported_trips_started`, valid unique dates and nonnegative integer counts; a model artifact directory; a target date or inclusive date range. The required historical feature window must be available and the artifact must be ready by the issue date.

**Output contract:** CSV with `forecast_date`, `issue_date`, `latest_feature_date` (the allowable recent-history cutoff), `predicted_trips`, `model_version`, `model`, `data_kind`, `latency_ms`, and selected feature values. The seasonal baseline may use observations older than the cutoff. Invalid data or missing history blocks prediction; the CLI writes an `.error.json` record and exits unsuccessfully for handled validation errors. Check the exit status and use fresh output paths to avoid reading stale predictions.

### Reproduce saved evidence without retraining

```cmd
python -m src.demo all --data data/summary_stats.csv --artifact artifacts/historical --output outputs/review_historical
python -m src.demo all --data data/summary_stats.csv --artifact artifacts/delayed --output outputs/review_delayed
```

`all` executes `validate`, `leakage`, `predict`, `monitor`, and `report`. Open the generated `dashboard.html` in each output directory. Existing official evidence can be viewed directly in `outputs/historical/dashboard.html` and `outputs/delayed/dashboard.html`. Use fresh directories for new runs to preserve the original evidence.

### Future data invariance test

The leakage demonstration adds 900,000 to unavailable observations in a temporary copy of the data, then independently reconstructs features and predicts using the same frozen artifact. The safe feature row must remain identical and the prediction difference must be at most 0.001. A deliberately unsafe target-inclusive rolling average must change (positive control).

| Saved leakage evidence | 0-day | 180-day |
| --- | ---: | ---: |
| Target date | 2025-04-05 | 2025-06-04 |
| Cutoff | 2025-04-04 | 2024-12-05 |
| Prediction before | 270,258.031 | 189,990 |
| Prediction after | 270,258.031 | 189,990 |
| Result | PASS | PASS |

See `outputs/{historical,delayed}/leakage.json`. This test addresses the specified inference leakage path, not every possible training or evaluation leakage mechanism.

## 8. Monitoring and incident response

Monitoring compares new batches with the selected model's frozen training reference. It records the full input snapshot's data quality, count-based feature shifts, mean prediction, per-row processing latency and available-label errors.

| Signal | Rule | Action |
| --- | --- | --- |
| Invalid input | Schema/count/date violation or excessive gaps | Reject input; investigate upstream |
| Missing dates within tolerance | Missing calendar dates detected | Alert; investigate and exclude incomplete windows |
| Feature mean shift | `abs(new_mean - train_mean) / train_std > 3`, at least 14 predictions | Investigate data and seasonality; evaluate retraining after labels arrive |
| Prediction mean | Record and compare across batches | Investigate unusual output changes; no separate automatic threshold |
| P95 latency | Greater than 5,000 ms | Investigate inference resources and batch runtime |
| MAE degradation | Available-label MAE greater than 1.5 times validation MAE | Investigate errors and compare challengers before retraining |

The thresholds are configurable engineering heuristics, not calibrated production service guarantees. P95 covers per-row feature construction and inference, excluding initial model loading and file I/O. Labels are used only if their simulated release date is at or before the requested `as_of` date. Drift is not proof of degraded accuracy.

### Saved 21-day monitoring evidence

| Indicator | 0-day | 180-day |
| --- | ---: | ---: |
| Normal count-feature shift (range) | 1.88–2.18 | 1.69 |
| Injected count-feature shift (range) | 14.99–16.77 | 14.75 |
| Normal mean prediction | 225,595 | 212,545 |
| Shifted mean prediction | 823,824 | 903,284 |
| Normal P95 latency (ms) | 170.138 | 7.706 |
| MAE after 21 labels arrive | 14,461.49 | 36,581.95 |
| Invalid input case | BLOCKED | BLOCKED |

The incident demonstration creates a deliberately shifted copy of the input counts, executes real inference again and monitors the resulting features. The unmodified input still reports an overall `ALERT` due to the three missing calendar dates, although its feature shifts do not exceed the drift threshold. The shifted input adds feature-drift alerts. The generated incident CSVs are artificial perturbations, not new official observations. Monitoring reports are saved locally; external notifications and automatic retraining are not implemented.

## 9. Testing, CI and reproducibility

```cmd
python -m pytest -v
python -m ruff check src tests --select E9,F63,F7,F82,F401
```

`tests/test_core.py` checks data validation and shared feature/split logic. `tests/test_integration.py` runs a small end-to-end training, inference and monitoring smoke test. The previous local test result was 21 passed; rerun the checks for the exact submission revision. `.github/workflows/ci.yml` configures Python 3.11, TensorFlow, dependency installation, Ruff and pytest on GitHub Actions. Hosted CI success is not claimed here.

Keep source, configuration, tests and documentation under Git version control. Grant the instructor/TA repository access and include the repository URL in the project report. The existing `.gitignore` excludes raw data, generated artifacts, outputs and caches; supply the necessary official snapshot and evidence separately in the submission package. Do not commit credentials, secrets or local environments.

For a test-only synthetic run (not evidence of real city performance):

cmd
python -m src.synthetic --out data/synthetic.csv
python -m src.train --data data/synthetic.csv --kind synthetic --output artifacts/synthetic_tf --delay 0 --epochs 3
python -m src.demo all --data data/synthetic.csv --artifact artifacts/synthetic_tf --output outputs/synthetic_tf


If retained, `example_evidence/` contains earlier synthetic experiments, not official Toronto results. The main results in this README refer exclusively to the supplied official-data artifacts and outputs. Fixed seeds and saved configurations aid reproducibility but do not guarantee bitwise-identical neural training on different platforms.

## 10. Repository and evidence map

```text
toronto_ridehailing_mlops/
  README.md
  requirements.txt
  requirements-mlflow.txt
  Makefile
  configs/default.json
  src/                       # validation, features, training, inference, monitoring, demo
  tests/                     # unit and integration tests
  .github/workflows/ci.yml    # automated tests and lint configuration
  data/summary_stats.csv     # submitted official snapshot
  artifacts/historical/      # 0-day experiments and trained artifacts
  artifacts/delayed/         # 180-day experiments and trained artifacts
  outputs/historical/        # official-data predictions, monitoring and leakage evidence
  outputs/delayed/           # official-data predictions, monitoring and leakage evidence
  docs/                      # architecture and demo guides
```

| Course requirement | Evidence |
| --- | --- |
| Dataset/problem definition | This README, `src/core.py`, manifest quality and split records |
| Model training and experiments | `src/train.py`, candidate JSON and Keras artifacts, selected test and slice metrics |
| Automated training pipeline | `src/train.py`, `configs/default.json`, requirements and artifact identifiers |
| Deployment | `src/predict.py`, `src/live_demo.py`, `src/live_demo.html`, prediction CSVs |
| Monitoring | `src/monitor.py`, `src/demo.py`, `monitor_*.json` and HTML dashboards |
| Engineering | `tests/`, CI workflow, environment definition, Makefile and documentation |

See `docs/ARCHITECTURE.md`, `docs/DEMO_GUIDE.md` and `docs/LIVE_DEMO_GUIDE.md` for further implementation and demonstration instructions. The final project report and presentation are companion submission deliverables; any earlier draft report is not the final report.

## 11. Limitations, future work and attribution

The current experiments simulate two fixed availability scenarios using a revised public snapshot rather than verified historical release vintages. The models operate on city-wide daily completed trips; they are not validated for real-time dispatch, individual platforms or finer geographical/time resolution. The seasonal baseline's win under a 180-day delay does not establish that it wins under every real reporting lag. Further experiments on matched test dates, actual reporting delays, alternative models and timely external information (weather, holidays and events) would improve the evaluation. Scheduled production deployment, prediction intervals, external alert delivery and automated retraining are not implemented.

External resources include the City of Toronto dataset, TensorFlow/Keras, NumPy, pandas, pytest, Ruff and GitHub Actions; MLflow is optional.  and we use the ai to help us to organize and provide sugessstion and so on.
