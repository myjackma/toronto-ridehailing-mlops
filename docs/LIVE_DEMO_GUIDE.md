# Live demo (12 minutes)

Prerequisites: use the existing project with the missing-dates patch, official CSV, and both trained artifact directories. No new package is required. Do not replace the old report or trained artifacts.

From the project root in Anaconda Prompt:

```cmd
conda activate toronto_mlops
python -m src.live_demo
```

Open http://127.0.0.1:8765 in Chrome/Edge. Keep the terminal open. Ctrl+C stops the server. If the port is busy, `python -m src.live_demo --port 8766` and open the matching port. The service binds only to localhost and is not intended for network/production deployment. It checks CSV and artifact hashes. Every launch creates a new evidence directory under `outputs/live_demo/`. The original CSV and model files are read-only. No internet connection is required.

## Suggested sequence

| Time | Screen / action | What to say |
|---|---|---|
| 0:00–1:00 | Overview, historical | City-wide completed trips, offline historical scenario. Show saved test forecast chart. |
| 1:00–2:30 | Data pipeline → Run data validation | Three missing dates; reindex; no imputation; chronological split. This runs real Python. |
| 2:30–4:00 | Experiments | Show validation-based selection and held-out metrics. These are stored experiment records, not a live training run. |
| 4:00–5:30 | Live inference → Predict selected date; optionally run 21-day batch | Saved Keras model, feature cutoff, version and predicted count. No retraining. |
| 5:30–8:00 | Leakage test → Run live leakage test | Same frozen model before/after perturbation; safe features unchanged; unsafe rolling feature changes. |
| 8:00–10:30 | Monitoring → Execute monitoring & inject drift | Real inference on shifted input, threshold, invalid input blocked, label evaluation and actions. Distinguish full CSV audit from feature drift. |
| 10:30–12:00 | Switch to 180-day delay; Experiments or Leakage | Show different model selected, explain availability rather than event time. If rehearsed timing permits, rerun leakage here. |

Preflight: run all buttons at least once beforehand, and run `python -m pytest -v` in a separate terminal. Keep the original static dashboards and terminal commands as a backup. If the professor requires live training, demonstrate `python -m src.train --data data/summary_stats.csv --kind official --output artifacts/rehearsal_new --delay 0` in a second terminal (choose a fresh output path). Do not claim the overview or experiments tab is performing training. The full training duration is hardware-dependent, so pre-train the demonstration artifacts.

The interface calls `src.demo.run`, `src.predict.predict`, and existing validation/monitoring logic. The monitor audits the entire snapshot, not only the as-of date; the UI separates this audit from feature-shift alerts but does not change the underlying algorithm. Incident data is synthetic perturbation of the supplied snapshot. No external email/pager notifications are sent. The reporting delay is an assumption, not actual archived release history. Test metrics are only for the already-selected models.
