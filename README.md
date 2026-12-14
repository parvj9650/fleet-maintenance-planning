# Fleet Maintenance Planning

A machine learning system that decides which commercial vehicles to inspect, and how much to budget for spare parts, so that total maintenance cost is as low as possible. Built by a team of three for a Kaggle competition in a university machine learning course.

We train on 56,000 labelled vehicles from one depot (170 sensor readings each) and make decisions for 20,000 vehicles from a new depot. Only 397 of the training vehicles (0.71%) failed, and some sensors behave differently at the new depot.

**Result:** our best public leaderboard score was 18,390.68 (total cost, lower is better), 19% below our first baseline of 22,669.51.

**Built with:** Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost

## My role

I'm Parv Jain. I was mainly responsible for the data, feature and prediction parts of the pipeline:

- **Training data:** chose which vehicles to learn from and weighted them by how long each was observed, so that vehicles tracked for a short time are not treated as confirmed healthy.
- **Fixing the sensor mismatch:** corrected ten shifted sensor columns and two sensors with a different scale at the new depot.
- **Feature engineering:** wrote the shared functions that turn 170 raw sensors into 446 model features.
- **Prediction workflow:** built the steps that find the saved model and data, predict for 20,000 vehicles, check the output and export it.
- **Experiments:** tested PCA and clustering features with nested validation. They did not help enough, so we left them out.

My teammates' work is listed under [Team](#team).

## The decision

For each vehicle the model outputs a `flag` (1 = inspect) and a `budget` for parts. With actual repair cost `c` and budget `b`:

| Decision | Cost |
|---|---|
| Inspect | `10 + 0.20 × max(c − b, 0) + 0.02 × max(b − c, 0)` |
| Skip | `c` (zero if the vehicle does not fail) |

## Approach

1. **Clean the data.** Keep failures and vehicles followed for at least 180 days, and give shorter follow-ups less weight. Fix the shifted sensor columns `s054`–`s063` and the scale differences in `s120` and `s122` in the test data.
2. **Build features.** Missing-value flags, sensor histogram shares, ratios between sensors, percentile ranks and row summaries.
3. **Predict failure risk.** A 10-fold blend of LightGBM, CatBoost and XGBoost, with calibrated probabilities.
4. **Predict repair cost.** A range of likely costs for each vehicle, from tree models, Elastic Net and quantile regression.
5. **Decide.** Inspect when the expected cost of inspecting is lower than the expected cost of skipping. The budget is then refined with a 25% blend of a support vector regression (SVR) estimate.

The SVR blend was kept because it lowered cost on every validation check:

| Validation cost (scaled to 20,000 vehicles) | Without SVR | With 25% SVR |
|---|---:|---:|
| Vehicles with a known outcome | 15,708 | 15,520 |
| Vehicles with full 365-day follow-up | 14,048 | 13,998 |
| Full follow-up, weighted to resemble the new depot | 31,459 | 31,023 |

These gains may be slightly optimistic, because the blend was checked on the same out-of-fold data used to compare the options. The [final report](reports/final_report.pdf) covers the analysis and limitations in full.

## Repository structure

```
├── notebooks/
│   ├── 01_training.ipynb           Full training pipeline
│   └── 02_inference.ipynb          Predictions from the saved model
├── experiments/                    Earlier notebooks, kept for reference
├── models/                         Trained model used for the final submission
├── results/                        Final submission and validation comparison
├── reports/                        Final report
├── data/                           Put the competition CSV files here
└── requirements.txt
```

## Running it

You need Python 3.13.

```bash
pip install -r requirements.txt
```

The competition data is not included. Download `train.csv` and `test.csv` from the Kaggle competition (`mlprojectfleet2`) and put them in `data/`.

- **Predict with the saved model:** run `notebooks/02_inference.ipynb`. It only needs `test.csv`.
- **Train from scratch:** run `notebooks/01_training.ipynb`. It fits ten folds of several models on the CPU, so expect it to take a while.

Both notebooks write to `outputs/`. To predict with a model you trained yourself, set `FLEET_ARTIFACT_PATH` to the new `fleet_model.joblib`. On Kaggle, attach the competition data, and for inference attach the trained model too.

The model was trained on Kaggle (Linux), and its XGBoost parts are stored in XGBoost's cross-platform format so that it also loads on Windows. Running the inference notebook on Windows reproduces `results/submission.csv` exactly.

The model file is a Python pickle, so only load copies you trust, and use the library versions in `requirements.txt`.

## Experiments

These notebooks show how the solution developed, in order. They were written for Kaggle, so some file paths need changing to run elsewhere.

| Notebook | What it explores | Name in the report |
|---|---|---|
| `01_exploration_and_baseline` | Data exploration and the first baseline | `mlproject` |
| `02_depot_sensor_shift` | Sensor differences between the two depots | `mlfleetnotebook` |
| `03_pca_and_clustering` | PCA and clustering features (not kept) | `fleet_v7_kaggle` |
| `04_cost_based_decisions` | Choosing inspections by expected cost | `FleetManager_CostOptimized` |
| `05_missed_failures` | Which failures get missed, and autoencoder features (not kept) | `20kversion` |
| `06_followup_weighting` | Follow-up weighting and sensor histogram features | `FleetManagerImproveUpon20k` |
| `07_repair_cost_models` | Better repair-cost modelling | `Fleet_19k_Improved_CPU` |
| `08_inspection_margin` | Stricter inspection policy and saved models | `Fleet_18900_Improved_CPU` |

The report was written before the files were renamed. It calls the two final notebooks `Group-25_Training` and `Group-25_Inference`.

## Team

- **Parv Jain:** training data, sensor correction, features, and the prediction workflow
- **Sumit Kumar:** failure-risk models, probability calibration, repair-cost models, and the shared prediction functions used for inference
- **Rishi Sharma:** first baseline, inspection and budget decisions, SVR budget refinement, and model checks

We compared ideas, reviewed results and improved the models together.
