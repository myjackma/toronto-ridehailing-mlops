# 18-minute final presentation | 13 minutes live

Before class: Run real data training on TensorFlow, both availability scenarios, full tests, CI on GitHub, and all demo steps. Keep a terminal in the repo, browser dashboard open, full experiment records and a backup copy of generated HTML. Use the actual official runs, not bundled synthetic results. Run each command below separately with fresh paths. All times are proposed, not course-mandated.

| Time | Mode | What to show |
|---|---|---|
| 0–2 | Slides | Business problem, target definition and data limitations |
| 2–4 | Slides | Architecture, two availability scenarios, leakage definitions |
| 4–6 | Live | `src.demo validate`: actual split dates, counts, embargo |
| 6–10 | Live | `src.demo leakage` twice (historical and delay-aware); pytest leakage tests |
| 10–12 | Live | Run short pipeline in new folder; show genuine full experiment records and selection |
| 12–14 | Live | `src.demo predict`: independent saved-model forecast, version and feature cutoff |
| 14–16 | Live | `src.demo monitor`: shifted input -> inference -> alert, negative input -> reject, delayed labels |
| 16–17 | Live | GitHub Actions actual run and tests; open dashboard |
| 17–18 | Slides | Findings, limitations and future work |

## Commands to paste (PowerShell)

```powershell
$d='data/summary_stats.csv'
$a='artifacts/historical'
$o='outputs/live_historical'
python -m src.demo validate --data $d --artifact $a --output $o
python -m src.demo leakage --data $d --artifact $a --output $o
python -m src.demo leakage --data $d --artifact artifacts/delayed --output outputs/live_delayed
python -m pytest -q tests/test_core.py -k 'temporal or lag or invariance or scaler or consistency'
python -m src.train --data $d --kind official --output artifacts/live_short --epochs 3
python -m src.demo predict --data $d --artifact $a --output $o
python -m src.demo monitor --data $d --artifact $a --output $o
python -m src.demo report --data $d --artifact $a --output $o
Start-Process "$o/dashboard.html"
```

Use a new `artifacts/live_short` suffix for repeat rehearsals. Have a pre-run result if training is slow; do not claim a recorded run is live.

## Key lines to say

**Leakage:** “The prediction is made at the end of day t minus one. Every observed feature has a source date at or before the availability cutoff. Calendar features are known in advance. We deliberately modify all unavailable observations and rerun the same saved model. The safe prediction is invariant; an intentionally incorrect rolling feature changes. Our tests cover specified failure modes, not every possible leakage source.”

**Publication delay:** “Daily granularity is not the same as daily publication. We first simulate immediate historical observation, then repeat the experiment using a conservative 180-day release assumption. We embargo labels at the split boundaries as well. We do not claim archived point-in-time accuracy because the public snapshot may contain revisions.”

**Training:** “We convert a time series into causal supervised samples. Training fits weights and scalers, validation selects the model and early stopping epoch, and test evaluates the frozen winner only. A baseline is eligible to win.”

**Monitoring:** “We inject an artificial shift into a copy of the input, execute a real prediction job, and observe a statistical alert. A negative count blocks prediction. When labels become available, we can measure MAE; before that, input drift and latency are proxy signals. Drift is not itself proof of accuracy degradation or leakage.”

**CI:** “pytest verifies known properties; GitHub Actions runs those tests and lint automatically after a push. Production monitoring is different: it checks incoming batches.”

## Slides outline (five short slides)
1. Toronto daily trip-count forecasting: business and ML task.
2. Architecture: validation → leakage-safe features → experiments → saved artifacts → batch inference → monitoring.
3. Time-aware split and publication lag; live demo transition.
4. After live demo: actual official-run comparison, test MAE and slice results.
5. Limitations and next steps; acknowledge AI-assisted development and actual contributions.

## Q&A traps
- Why not LSTM? MLP with explicit causal lags is a simpler defensible baseline/challenger; architecture complexity does not guarantee better performance.
- Can we forecast tomorrow using public data? Not with yesterday's unpublished counts. Delay scenario requires a sufficient published history and a justified delay assumption; no live feed is claimed.
- Why validation gap? Validation labels must be available before model selection can be used for the first test issue.
- Why not random split? Future labels and temporal dependencies contaminate an honest future evaluation.
- Why is test MAE shown once? Selecting on test destroys independence. No test-based retuning.
