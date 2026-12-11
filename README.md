# Greenest Adequate Model: code and results

Code, result files and per-observation predictions for the paper

> K.N. Amarnath, *Choosing the greenest adequate model: a non-inferiority procedure for energy-aware selection of predictive models*, submitted to the Journal of Applied Statistics.

The procedure tests every cheaper candidate model against a reference model with a one-sided non-inferiority test (margin δ), controls the family-wise error rate with Holm's step-down method, and selects the cheapest model shown to be adequate.

## Contents

| Folder | What it holds | Paper section |
|---|---|---|
| `simulation/` | `sim_pilot.py`, `GAM_pilot_simulation.ipynb`: pilot study (18 scenarios × 50 replications) | 4 |
| | `sim_full.py`, `GAM_full_simulation.ipynb`: full study (18 scenarios × 3 margins × 500 replications) | 4 |
| `application/` | `app_gam.py`, `GAM_application.ipynb`: six datasets, six models, five seeds, energy measured with CodeCarbon | 5 |
| `results/simulation/summary.csv` | One row per scenario, margin and rule (378 rows): error rates, power, cost ranks saved, Monte Carlo SEs | Table 2, Figure 1 |
| `results/application/runs.csv` | One row per dataset, seed and model (180 rows): energy, time, test Brier score and AUC, tuned hyperparameters | Table 3 |
| `results/application/selections.csv` | The model each rule selected in each split | Table 4 |
| `results/application/table_*.csv` | Summary tables as produced by the notebook | Tables 3–4 |
| `results/application/predictions/` | Predicted probabilities for every selection and test observation (180 files, `row, part, y, p`) | – |
| `results/application/provenance.json` | Hardware, library versions and settings of the application run | – |
| `scripts/make_figures.py` | Reproduces Figures 1 and 2 from the result files | Figures 1–2 |
| `figures/` | The two figures | – |

## How to reproduce

**Figures only (seconds):**

```bash
pip install -r requirements.txt
python scripts/make_figures.py
```

**Selection results from the saved predictions (minutes, no retraining):** the predictions folder lets anyone re-run the selection procedure and the comparison rules without refitting a single model.

```python
import sys; sys.path.insert(0, "application")
import app_gam
sel = app_gam.analyse("results/application")   # re-applies all rules
print(app_gam.summarise(sel))
```

**Full simulation (about 20 hours on free Google Colab):** open `simulation/GAM_full_simulation.ipynb` in Colab and choose *Runtime → Run all*. Results are saved to Google Drive after every 25 replications, so an interrupted run resumes where it stopped. Outside Colab, run `python -c "import sim_full; sim_full.run_all()"` from the `simulation` folder.

**Application (several hours on Colab):** open `application/GAM_application.ipynb` and choose *Run all*. The datasets are downloaded from their public sources (UCI, IBM, OpenML); they are not redistributed here. Energy figures depend on hardware, so a rerun will reproduce the selections closely but not the exact watt-hours.

## Reproducibility checks reported in the paper

- A rerun of 14 pilot scenarios on different library versions selected the same model in 99.9% of 14,700 comparisons.
- Resuming an interrupted simulation run gave identical selections.
- Re-running `analyse()` on the saved predictions reproduces `table_selection_summary.csv`.

## Software

Python 3.13; scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, CodeCarbon 3.3.3 (application run on Google Colab, AMD EPYC 7B12, 2 vCPUs, no GPU). See `requirements.txt` and `results/application/provenance.json`.

## Datasets

German Credit (UCI), Telco Customer Churn (IBM), Bank Marketing (UCI, call duration removed), Online Shoppers' Purchasing Intention (OpenML 46947), Default of Credit Card Clients (OpenML 42477), Give Me Some Credit (OpenML 46929). Full citations are in the paper.

## Licence

Code: MIT licence (see `LICENSE`). Result files and figures: CC BY 4.0.

## Citation

If you use this code, please cite the paper (details will be added on publication) and this repository (see `CITATION.cff`).

## Contact

K.N. Amarnath, School of Commerce and Management Studies (PG), Dayananda Sagar University, Bengaluru, India.
