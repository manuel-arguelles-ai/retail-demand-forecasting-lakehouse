# Retail Demand Forecasting Lakehouse on Azure Databricks

[![CI](https://github.com/manuel-arguelles-ai/retail-demand-forecasting-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/manuel-arguelles-ai/retail-demand-forecasting-lakehouse/actions/workflows/ci.yml)

🇪🇸 [Español](README.md) · 🇺🇸 **English**

An end-to-end **time series** project for a store chain: it ingests daily demand (store × product, three years) with real-world capture errors, cleans it with explicit rules, **profiles each series** before modeling, compares a **ladder of models** (naive → ETS/TSB → global LightGBM) under rolling-origin validation, produces **forecasts with intervals**, **reconciles them over a 1,072-node hierarchy**, **detects anomalies and regime changes** against the injected truth, and closes with **MLOps** (model registry, monitoring and a retraining rule). Everything runs as jobs, deploys as code, and every figure is checked against an independent calculation.

| | |
|---|---|
| **Data** | **Synthetic and reproducible** (fixed seed, known truth): 12 stores × 60 products = 720 series, 2023-01-01 → 2025-12-31, 711,875 clean rows, 25.2 % zeros. Trend, weekly and annual seasonality, a moving holiday, promotions, intermittent demand, outliers, one structural break, closed stores, new products and late data are labeled in [`qa/verdad.json`](qa/verdad.json). The chain is fictional |
| **Point forecast** | The global model scores MASE 0.745 vs 0.986 for naive and 0.816 for ETS at 7 days; its edge over ETS is **distinguishable** (difference −0.071, 95 % CI [−0.078, −0.064]) at all three horizons. 26 weekly origins, 511,152 28-day forecasts per model |
| **Intervals** | [p10, p90] coverage of **0.82** with LightGBM quantiles (nominal 0.80) and 0.85 with *conformal prediction*, which over-covers |
| **Hierarchy** | Summing the global model (*bottom-up*) is the best at every aggregate level (MASE 0.60 at the total vs 0.94 for ETS); reconciling ETS bases with MinT does **not** improve the aggregates. Reported as is |
| **Detection** | Regime change: 4 of 4 stores and 21 of 24 store × category groups; point anomalies: F1 0.93 on smooth series and **0.05 on lumpy ones**, where they cannot be detected |
| **MLOps** | Model registered in Unity Catalog with a `champion` alias; the retraining rule fired **9 days** after the injected break, through the challenger; the absolute-error signal never fired |
| **Verification** | **34 of 34 in-job checks** against a pandas oracle, 70 contract rules per phase with no violations, and 49 offline tests in CI |
| **Stack** | Azure Databricks (serverless) · Unity Catalog · Delta Lake · Auto Loader · PySpark · LightGBM · statsforecast · Prophet · MLflow · Lakeflow Jobs · Asset Bundles · ADLS Gen2 · Azure Data Factory · Bicep · GitHub Actions · Azure DevOps |
| **Run** | 101 minutes end to end, **triggered by Azure Data Factory** from an empty catalog: one orchestrator job plus eight stage jobs ([per-task durations](qa/evidencia/ejecucion_orquestador.json)). The backtest is 73 % of the time |

![Model ladder](docs/img/ts-escalera.png)

**See it without running anything:** the [34 checks](qa/evidencia/comparacion.txt), the [run log](qa/evidencia/ejecucion_orquestador.json), the [ADF run](qa/evidencia/adf_run.json), the result tables as [CSV](qa/evidencia), and the [limitations](#limitations).

## Architecture

```mermaid
flowchart TB
    SRC["GitHub<br/>synthetic CSVs"] --> ADF["Azure Data Factory<br/>Copy + Databricks Job"]
    ADF --> L[("ADLS Gen2<br/>external landing Volume")]
    L -- "Auto Loader" --> B[("Bronze<br/>all text")]
    B -- "rules + MERGE" --> S[("Silver<br/>+ quarantine")]
    S --> G[("Gold<br/>daily fact")]
    G --> P["Profiling<br/>ADI/CV², STL, ADF/KPSS"]
    G --> M["Ladder + rolling origin<br/>ETS · TSB · LightGBM"]
    M --> I["Intervals<br/>quantiles and conformal"]
    M --> J["Hierarchy · MinT<br/>aggregate Prophet"]
    G --> A["Anomalies and regimes"]
    M --> O["MLOps<br/>UC model, PSI, rule"]
    G --> V{"Validation<br/>vs. oracle"}
```

Deployed components (editable draw.io: [`docs/arquitectura/arquitectura.drawio`](docs/arquitectura/arquitectura.drawio)):

![Component architecture](docs/img/arquitectura.png)

## The pipeline, layer by layer

- **Bronze** keeps what arrived, **all as text**, through Auto Loader: two date formats and dirty values stay for audit and reprocessing.
- **Silver** applies explicit rules; invalid rows go to `silver.sales_quarantine` with their reason, and a conditional `MERGE` on (date, store, product) inserts late data and updates corrections. Input = silver + quarantine + exact duplicates is checked, and a second pass of the same batch must insert 0 and update 0 rows.
- **Gold** holds `fact_demand_daily` (711,875 rows) and the result tables.

| Defect | Initial batch | Incremental batch | Destination |
|---|---:|---:|---|
| Exact duplicate | 2,651 | 229 | Dropped and counted |
| Unknown store | 1,325 | 114 | Quarantine |
| Negative units | 1,322 | 114 | Quarantine |
| Null units | 1,979 | 170 | Quarantine |
| Correction of a loaded row | — | 3,311 | `MERGE` updates it |
| New or late row | 658,207 | 53,668 | `MERGE` inserts it |

**A day without a row is not a zero.** It means a closed store or an unlaunched product; inventing zeros would contaminate lags, averages and scales. The series panel keeps `NaN`.

## Series profiling

![Decomposition of the total series](docs/img/ts-descomposicion.png)

- **Demand classification** (Syntetos-Boylan, ADI 1.32 / CV² 0.49): 303 **smooth**, 153 **erratic**, 119 **intermittent**, 145 **lumpy** series; it matches the oracle.
- **Stationarity:** the total series is **non-stationary** (ADF p = 0.27, KPSS p = 0.01) and becomes stationary after one difference.
- **STL (period 7):** seasonal strength 0.85, trend strength 0.88, autocorrelation 0.91 at lag 7.

## Modeling

### Design considerations

1. **A ladder of models with paired comparison.** Each rung must beat the previous one with a 95 % CI on the **difference** in MASE (bootstrap); if it does not, it is reported as is.
2. **Rolling origin, never a single split.** 26 weekly origins (Jun 11 → Dec 3, 2025); at each one **everything is retrained** with data up to that day and the next 28 are forecast. Reported horizons: 1, 7 and 28.
3. **No leakage.** No feature uses data after the origin. Only the calendar and **planned promotions** are known in advance; future prices and sales are not used.
4. **A missing day is not a zero.** Statistical models cannot take `NaN`, so there a gap is filled with the same weekday of the previous week; the global model keeps the `NaN`s.
5. **Common rows.** Metrics are computed only on rows **every** model can forecast, so none wins by facing fewer hard cases.
6. **No hard-coded values.** Origins, horizons, hyperparameters and thresholds live in [`config/parametros.yaml`](config/parametros.yaml); a job can override any key. There is no hyperparameter search.

### The models

| Model | What it is |
|---|---|
| **Naive** / **Seasonal naive** | Last value / same weekday of the previous week |
| **ETS** | statsforecast `AutoETS`, seasonal period 7, one per series |
| **TSB** | Teunter-Syntetos-Babai (α = 0.2), for intermittent demand |
| **Global LightGBM** | **One model for all 720 series**: 250 trees, rate 0.06, 63 leaves, **Tweedie objective** (power 1.3), forecasts clipped at ≥ 0 |

**Why a global Tweedie model.** One model per series has little data on intermittent series; a global one **shares information** across similar series. Tweedie admits exact zeros and skewed positive values. **Direct multi-horizon:** each row is (series, origin τ, horizon *h*) with features computed only up to τ and the target at τ + *h*, with *h* as a feature, so one model forecasts 1…28 days without recursive error accumulation. Training uses weekly origins over the last 130 weeks and 13 training horizons.

**The 21 features:** recent level (`m7`, `m28`, `m91`, `ultima`, `tendencia`), intermittency (`sd28`, `z28`, `recencia`), weekly seasonality (`mismo_dow`, `dow`), annual seasonality (`anual`, `doy_sin`, `doy_cos`), holidays (`feriado`), promotions (`promo`, `promo28`), product age for cold start (`edad`), identity (`store`, `cat`, `reg`) and the horizon (`h`).

## What each feature contributes

Two different questions, answered separately ([`tools/aporte_variables.py`](tools/aporte_variables.py), over 13 of the 26 origins): **gain importance** (how much the model *uses* a feature) and **group ablation** (how much MASE *worsens* if the model is retrained *without* the group). A feature can have a lot of gain and contribute little because another one substitutes it.

![Feature contribution](docs/img/ts-aporte-variables.png)

| Group (MASE worsening when removed) | h = 1 | h = 7 | h = 28 |
|---|---:|---:|---:|
| **Recent level** | **+0.026** | **+0.031** | **+0.027** |
| **Promotions** | **+0.016** | **+0.015** | **+0.015** |
| **Annual seasonality** | **+0.004** | **+0.005** | **+0.010** |
| Weekly seasonality | −0.001 | *−0.002* | **+0.023** |
| Product age | +0.008 | +0.009 | +0.009 |
| Identity | +0.003 | +0.005 | +0.005 |
| Holidays | −0.001 | +0.002 | +0.001 |
| Intermittency and variability | +0.000 | +0.001 | +0.001 |

(Bold: 95 % CI across origins excludes zero and the group helps; italics: the only one slightly below zero. Full intervals in [`qa/evidencia/aporte_variables.json`](qa/evidencia/aporte_variables.json).)

- **Recent level explains almost everything:** `m91` and `m28` carry 82 % of the gain.
- **Promotions contribute clearly** in all three horizons; they are the only external information known in advance that changes the forecast.
- **Weekly seasonality only helps at 28 days.** At 1 day removing it does not hurt and at 7 days it improves marginally. An **unverified** hypothesis: per series the weekday signal is weak against noise (seasonal naive does not beat naive), although at chain level it is strong.
- Holidays, intermittency, store identity and product age **are not distinguishable from zero** with 13 origins.
- **Scale matters:** no group moves MASE by more than about 0.03, while going from ETS to the global model moves it by 0.07. The value is in the whole model, not in one star feature.

## Point-forecast results

MASE with 95 % CI from a week-block bootstrap:

| Horizon | Model | MASE [95 % CI] | WAPE | Bias |
|---|---|---|---:|---:|
| **h = 7** | Naive | 0.986 [0.932, 1.044] | 0.497 | −0.072 |
| | Seasonal naive | 0.990 [0.938, 1.045] | 0.499 | 0.017 |
| | ETS | 0.816 [0.784, 0.851] | 0.399 | 0.050 |
| | TSB | 0.824 [0.783, 0.868] | 0.405 | −0.014 |
| | **Global LightGBM** | **0.745 [0.711, 0.781]** | **0.356** | −0.003 |
| **h = 28** | ETS | 0.829 [0.795, 0.864] | 0.418 | 0.072 |
| | **Global LightGBM** | **0.745 [0.711, 0.781]** | **0.365** | 0.015 |

[Full table](qa/evidencia/ts_metricas.csv) and [paired comparisons](qa/evidencia/ts_escalera.csv). The global model beats ETS and TSB at all horizons (MASE differences from −0.067 to −0.084, CIs below zero) and the job **fails** if that stops holding. Seasonal naive does not beat naive. The local (Mac) and cluster backtests agree to the third decimal.

**Why not MAPE or sMAPE.** With 25.2 % zeros MAPE does not exist and sMAPE equals 2 for **any** positive forecast when the actual is 0 ([`tests/test_metricas.py`](tests/test_metricas.py) shows it with numbers). The metrics are **MASE** (error scaled by the in-sample seasonal naive), **WAPE**, **bias** and **RMSE**; for intervals, **pinball** and coverage.

## Forecasts with intervals

![28-day forecast with uncertainty](docs/img/ts-pronostico-intervalos.png)

**Quantile regression** (three LightGBM models at 0.1, 0.5, 0.9; quantile crossing avoided with a running maximum) and **split conformal prediction** with moving calibration (only residuals from earlier origins whose target was already observed; signed residuals normalized by each series' scale).

![Coverage](docs/img/ts-cobertura.png)

LightGBM quantiles reach **0.82** coverage at 7 and 28 days (nominal 0.80, tolerance ±0.05, enforced by the validation). **Conformal over-covers** (0.85) with ~9 % wider intervals and no better pinball loss.

## Hierarchy and reconciliation

1,072 nodes in nine levels; six origins, horizons 7 and 28, five approaches.

![Hierarchical reconciliation](docs/img/ts-jerarquia.png)

| Level (mean per-node MASE) | ETS unreconciled | Bottom-up ETS | Top-down | MinT-shrink | **Bottom-up global** | Prophet |
|---|---:|---:|---:|---:|---:|---:|
| Total | 0.94 | 1.80 | 0.94 | 1.26 | **0.60** | 1.41 |
| Region | 0.99 | 1.45 | 1.15 | 1.13 | **0.69** | 1.46 |
| Category | 0.96 | 1.30 | 0.91 | 1.05 | **0.71** | 1.21 |
| Store | 0.95 | 1.18 | 1.00 | 0.99 | **0.68** | — |
| Base (720) | 1.25 | 1.25 | 1.17 | 1.22 | **1.08** | — |

(Not comparable with the point-forecast table: this averages per node with each node's scale.) **MinT does not improve aggregates when the bases are ETS**; it only helps slightly at the base and store × category levels. **Summing the global model wins at every level** and is coherent by construction: the best hierarchy result comes from a better base model, not from a reconciliation technique. **Prophet loses to ETS** at the aggregate levels where it is evaluated. Coherence is exact (bases clipped at ≥ 0, aggregates recomputed as sums).

## Anomalies and regime changes

![Regime change and anomalies](docs/img/ts-regimen-anomalias.png)

**Point anomalies** (robust residual against the median of the same weekday over 8 weeks, one threshold per demand class chosen on pre-2025 data and evaluated in 2025): F1 **0.93** smooth, 0.79 intermittent, 0.36 erratic, **0.05 lumpy**. A single threshold gave 0.26 overall: on lumpy demand a legitimate large order is indistinguishable from an outlier; this is a limit of the problem, not of the threshold.

**Regime change.** A 30 % level drop in the South region was injected on 2025-09-01. The detector compares each store (or store × category) with the **rest of the chain**, applies binary segmentation and CUSUM, and **counts only a relative drop ≥ 15 %** (when a group falls the rest shrinks and healthy ones appear to rise). Result: **4/4** stores (precision 1.00, recall 1.00) and **21/24** store × category groups (precision 0.95, recall 0.88); online CUSUM (h = 10, chosen by simulation: 38 % false alarms at h = 5 vs 4 % at h = 10) detects them with a mean delay of 2 weeks.

## MLOps

![Frozen vs retrained model](docs/img/ts-monitoreo.png)

The model is registered in Unity Catalog as `tsdemand.ml.demand_global_h28` with the `champion` alias. A **frozen** model (trained once) is compared with the model retrained weekly: right after the break in the South MASE is 0.90 vs 0.68, and the gap closes to ~0.03 as the recent-level features adapt. The **retraining rule** has three signals (each over two consecutive origins): rolling MASE > 1.15 × the prior validation MASE, PSI > 0.25 on any monitored feature, or a retrained challenger beating the served model by > 15 %. Against the injected break: the **challenger fired at 9 days**, the **PSI at 23 days**, and the **absolute error never did** (the frozen model only got ~6 % worse than its reference).

## Infrastructure

Provisioned with **Bicep** in its own resource group ([`infra/bicep`](infra/bicep)): ADLS Gen2 account with one container, Access Connector, Azure Data Factory and the roles. An existing Azure Databricks workspace is reused: **no new network or NAT gateway**, all serverless. **Least privilege:** no account keys; `Storage Blob Data Contributor` only on the container; the Access Connector also holds `Storage Blob Delegator` on the account (needed for Unity Catalog's delegation SAS when keys are disabled; it grants no data access). ADF can only run the orchestrator job (`CAN_MANAGE_RUN`).

![Azure resources](docs/img/ui-recursos-azure.png)

## UI evidence

Screenshots of the real deployment, cropped to exclude accounts and unrelated projects.

![Orchestrator](docs/img/ui-00-orquestador.png)
![Initial ingestion](docs/img/ui-01-ingesta-inicial.png)
![Data quality](docs/img/ui-02-calidad.png)
![Incremental ingestion](docs/img/ui-03-ingesta-incremental.png)
![Profiling](docs/img/ui-04-perfilamiento.png)
![Modeling](docs/img/ui-05-modelado.png)
![Hierarchy](docs/img/ui-06-jerarquia.png)
![Regime and MLOps](docs/img/ui-07-regimen-mlops.png)
![Validation](docs/img/ui-08-validacion.png)
![ADF run](docs/img/ui-adf-ejecucion.png)
![Landing Volume](docs/img/ui-volumen-landing.png)
![Gold table](docs/img/ui-catalogo.png)
![Registered model](docs/img/ui-modelo.png)

## Data quality and verification

Layers from most preventive to most descriptive ([`docs/CALIDAD.md`](docs/CALIDAD.md)): explicit cleaning rules with quarantine; **YAML data contracts** ([`contracts/`](contracts), an ODCS v3 subset); **Delta constraints** derived from the contract (the engine rejects an invalid write); contract evaluation (70 rules per phase, 0 violations); profiling and drift; series profiling; and **validation against an oracle**.

[`qa/oraculo.py`](qa/oraculo.py) recomputes the control figures **with pandas only, reading the raw CSVs**, sharing no code with the notebooks. Notebook [`98_validacion`](notebooks/98_validacion.py) compares **34 figures** (9 after the initial load, 25 after the incremental) and fails the job if one differs. CI additionally runs 49 offline tests: reproducible data, contracts valid and violated by corrupt data, metrics against hand calculations, coherent reconciliation, detectors, retraining rule, bundle and configuration.

## Orchestration and CI/CD

One job per stage and an orchestrator with *Run Job* tasks ([`databricks.yml`](databricks.yml), Asset Bundle, serverless with pinned dependencies); an email alert goes to the `alert_email` variable if the orchestrator fails (the repository only ships `alertas@example.com`). **GitHub Actions** runs [CI](.github/workflows/ci.yml) and a [deployment](.github/workflows/deploy.yml) workflow (skipped without secrets); [`azure-pipelines.yml`](azure-pipelines.yml) is an **example that has not been executed**. **Azure Data Factory** ([`infra/adf`](infra/adf)) copies the CSVs from the repository to the container and triggers the orchestrator (deployed by REST because `az` drops the `DatabricksJob` activity type).

```mermaid
flowchart LR
    A["1 · initial ingestion"] --> Q1["2 · quality"] --> V1{"3 · validation"}
    V1 --> B["4 · incremental ingestion<br/>+ idempotent 2nd pass"] --> Q2["5 · quality"] --> P["6 · profiling"] --> M["7 · modeling"]
    M --> J["8 · hierarchy"]
    M --> R["9 · anomalies, regime, MLOps"]
    J --> V2{"10 · final validation"}
    R --> V2
    M --> V2
```

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas pytest pyyaml scipy statsmodels pyarrow
pytest -q                                   # 49 offline tests
export DATABRICKS_BUNDLE_ENGINE=direct
databricks bundle deploy -t prod --var managed_location=abfss://... --var landing_url=abfss://... --var alert_email=<email>
databricks bundle run    -t prod ts_orchestrator <same --var>
```

Step-by-step guide (Bicep, Unity Catalog, ADF, rerunning, diagnostics): [`docs/EJECUCION.md`](docs/EJECUCION.md). Design decisions: [`docs/DISENO.md`](docs/DISENO.md). The documentation inside `docs/` is in Spanish.

## Limitations

- **Synthetic data.** Dynamics, promotions and breaks are simulated: good for demonstrating and **verifying a method against known truth**, not for claims about a real chain.
- **One injected break.** Regime detection and the anomaly, regime and retraining thresholds were calibrated **looking at this data**; with one break it is unknown how they generalize.
- **Anomalies on lumpy demand cannot be detected** (F1 0.05) and recall on erratic series is 0.26.
- **MinT reconciliation did not help** aggregates with ETS bases; the gain came from a better base model. **Prophet loses** to ETS where it was evaluated. **Conformal over-covers.**
- **The absolute-error monitoring signal was blind** to the break; the signals that worked (challenger, PSI) have their own cost (shadow retraining, false alarms on harmless shifts).
- **Feature contribution** is measured with 13 origins and one retraining per group; correlated groups substitute each other, so a group's contribution can be understated. The short-horizon weekly-seasonality hypothesis was not verified.
- **Compute cost.** The backtest takes 74 minutes on serverless (73 % of the run) because it retrains everything at 26 origins and fits ~18,700 ETS models.
- **No cold-start comparison** against a dedicated baseline for the 8 new products.
- **Naming.** Operational names are in Spanish and the business data model in English (as the source system), but some English remains in what was deployed (`pl_tsdemand_ingest`, `tsdemand-orchestrator`, `forecast_*`, `load_log`). They were not renamed so the code matches exactly what was executed and the screenshots.
- **Email alert:** configured, but delivery was not verified. **ADLS container screenshot:** the portal lists blobs with the user's identity, which has no data role on the account (deliberately not granted); the landing contents are shown from Unity Catalog.

## License and authorship

MIT. Design and code by Manuel Argüelles. The patterns (medallion with MERGE, data contracts, oracle validation, jobs and Asset Bundles) follow [wind-farm-lakehouse-databricks](https://github.com/manuel-arguelles-ai/wind-farm-lakehouse-databricks), the sibling energy project.
