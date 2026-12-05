# Architecture and contracts

```mermaid
flowchart TD
 A[City of Toronto CSV or labeled synthetic fixture] --> B[Schema and daily quality gate]
 B --> C[Causal lag and rolling features]
 C --> D[Chronological splits with label embargo]
 D --> E[Train-only scalers and Keras training]
 E --> F[Baseline and two MLP experiment records]
 F --> G[Validation selection lock]
 G --> H[Held-out test evaluation]
 G --> I[Versioned model and preprocessing manifest]
 J[Available historical CSV and forecast dates] --> K[Batch inference with availability cutoff]
 I --> K
 C -. Shared feature code .-> K
 K --> L[Prediction CSV and latency/feature logs]
 L --> M[Monitoring and alert JSON]
 J --> M
 H --> N[HTML evidence dashboard]
 M --> N
 O[pytest and GitHub Actions] -. Quality gates .-> B
 O -. Quality gates .-> C
 O -. Smoke test .-> K
```

- `dt`: daily date. `reported_trips_started`: nonnegative integer count; one row per date, contiguous daily calendar. No actual target-day or future observations become predictors.
- `lag_recent` = t−(D+1); `lag_season` = t−7 for D<7 or t−364 otherwise. `rolling_7/14` end at t−(D+1); known calendar encodings use target date. Delay D is an explicit scenario parameter.
- Fit labels must be available before the validation period begins; validation labels used for final selection must be available before test begins. Early stopping uses validation retrospectively. Test held out until selection.
- Batch inference loads model/scaler; validates artifact hashes and ready date; slices history at cutoff; builds features using identical formulas; emits prediction CSV. The full input CSV is quality-validated before slicing.
- Monitor uses frozen training reference, feature mean shifts, per-row latency and delayed available-label MAE. Invalid input blocks; drift triggers investigation; retraining is a documented decision, not automatic.
