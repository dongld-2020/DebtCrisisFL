# DebtCrisisFL: a federated learning benchmark for public debt crisis nowcasting

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

**DebtCrisisFL** is a benchmark and baseline framework for federated learning (FL) on
country-level macro-financial data. Each of the 266 countries/regions is one FL client.
The main task is **nowcasting**: classifying whether a country is in a debt-crisis state
in the *same* quarter from indicators observed in that quarter. A genuine
*k*-quarter-ahead forecasting option is also provided.

> FL keeps each country's raw data local (decentralized training). It does **not** by
> itself provide formal privacy guarantees; no differential privacy or secure aggregation
> is implemented here.

## Dataset

| Item | Value |
|---|---|
| Source file | `Raw_Data_DebtCrisis.xlsx` (sheet `Data-raw`), IMF and World Bank indicators |
| Coverage | 266 countries/regions, 2000Q1–2022Q4, 24,574 rows (incl. 102 duplicated country-quarters) |
| Predictors | 25 (26 indicator columns minus the circular `TotalDebt%`) |
| Target | binary `CrisisIndex` (named `CrisisIndexTotal` in the benchmark files) |
| Split | chronological: Train ≤ 2015 (clients), Validation 2016–2018, Test 2019–2022 |
| Missing values | 43.6 % of indicator cells; zero imputation in the main specification |

Prepared benchmark: `data_benchmark_DebtCrisis.xlsx` (sheets `Global_Val`, `Global_Test`
and one sheet per client with Train-period data only) and `client_train_class_counts.csv`.

## Files

| File | Purpose |
|---|---|
| `prepare_debtcrisisfl.py` | Builds the benchmark (chronological split, Train-only scaling, optional imputation strategy `zero`/`mean`/`median`/`locf`, optional forecast horizon) |
| `fl_common.py` | Models (DeepNN, TransformerNN, ResidualNN), adaptive focal loss, FedProx / FedNoLoWe, evaluation |
| `run_grid_search.py` | Grid search with Validation-only selection; Test evaluated once |
| `run_baselines.py` | Centralized Logistic Regression, Random Forest and centralized neural baseline |
| `revision_lib.py` | In-memory benchmark builder + training/evaluation helpers + statistics (CIs, paired cluster bootstrap, McNemar) |
| `run_revision_experiments.py` | Confirmatory runs, imputation sensitivity, forecasting horizons, rolling-origin robustness |
| `analyze_revision.py` | Produces the revision tables (`results_revision/*.csv`) and `Fig2.pdf` |

## Installation

```bash
git clone https://github.com/dongld-2020/DebtCrisisFL.git
cd DebtCrisisFL
pip install -r requirements.txt
```

## Reproducing the paper

```bash
# 1. benchmark (already included; re-create if needed)
python prepare_debtcrisisfl.py

# 2. main results (Tables 3-4 of the paper)
python run_grid_search.py --model residualnn --algo fednolowe --n_seeds 5
python run_grid_search.py --model residualnn --algo fedprox  --n_seeds 3
python run_grid_search.py --model deepnn --algo fedprox --n_seeds 5
python run_grid_search.py --model transformernn --algo fedprox --n_seeds 5
python run_grid_search.py --model residualnn --algo fednolowe --include_low_minority_clients   # eligibility ablation
python run_baselines.py --centralized_model residualnn --n_seeds 5

# 3. second-round revision analyses (Tables 5, 6, 9-11 and Fig 2)
python run_revision_experiments.py --stage main          # confirmatory re-run, stores predictions
python run_revision_experiments.py --stage impute        # 6 missing-value strategies
python run_revision_experiments.py --stage horizon       # k = 1, 2, 4, 8 quarters ahead
python run_revision_experiments.py --stage horizon_locf  # k = 4 with LOCF imputation (Fig 2b)
python run_revision_experiments.py --stage rolling       # rolling-origin splits + duplicate removal
python analyze_revision.py
```

On a 2-core CPU one federated run takes about 30 s; all revision stages together take
roughly 1.5 hours. Results are deterministic for a fixed seed *and* a fixed
hardware/thread configuration; across machines, macro-F1 can differ by up to about 0.01.

## Key results (nowcasting, Test 2019–2022, macro-F1)

| Model | Macro-F1 (5 seeds) | 95 % country-cluster bootstrap CI |
|---|---|---|
| Random Forest (centralized) | 0.821 | [0.781, 0.854] |
| ResidualNN / FedProx (FL) | 0.761 | [0.716, 0.797] |
| ResidualNN / FedNoLoWe (FL) | 0.759 | [0.714, 0.796] |
| DeepNN / FedProx (FL) | 0.756 | [0.713, 0.796] |
| Logistic Regression (centralized) | 0.754 | [0.714, 0.789] |
| ResidualNN (centralized) | 0.726 | [0.678, 0.771] |
| TransformerNN / FedProx (FL) | 0.632 | [0.557, 0.697] |

Random Forest is significantly better than every federated model; the differences among the
ResidualNN/DeepNN federated configurations (including FedNoLoWe vs FedProx) are not
statistically significant. See the paper for imputation, horizon and robustness analyses.

## Methods in brief

* **FedProx** adds a proximal term to the local objective; server aggregation weights are
  proportional to (client size × quality score).
* **FedNoLoWe** weights client models by their normalized local training loss
  (Le et al., 2025, PLoS One).
* **Adaptive focal loss**: γ increases linearly from γ_min to γ_max over the first 1,000
  local mini-batches; class weights are inverse-frequency weights from Train-period counts only.
* **Client selection**: clients with ≥ 8 Train-period crisis quarters are eligible (78 of 266);
  sampling probability is proportional to a quality score.
