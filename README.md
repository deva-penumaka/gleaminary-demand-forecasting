# Fresh Retail Demand Forecasting & Stockout Analytics

[![Forecast CI](https://github.com/deva-penumaka/gleaminary-demand-forecasting/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/deva-penumaka/gleaminary-demand-forecasting/actions/workflows/ci.yml)

## Executive summary

When a shelf is empty, customers may leave without buying. A drop in recorded sales can therefore reflect limited availability even when demand remains strong. Using that drop to set the next order can repeat the shortage.

This project compares four ways to forecast **seven days of recorded sales** and helps planners investigate forecast misses alongside stockout history. Gradient boosting reduced weighted absolute percentage error (WAPE) by **8.87%** relative to a four-week weekday average in a historical backtest. Estimating unconstrained demand remains a planned extension.

[Download the dashboard](output/Gleaminary-Forecast.html) · [Review the scores](output/scores.csv) · [Explore the data dictionary](docs/data-dictionary.md)

## Business problem

Production planners need to decide how much to make before stores place replenishment orders. Too little supply can cause stockouts and lower customer service levels. Too much can leave stores with excess perishable inventory that expires before it sells.

Before reducing production after a weak sales week, check when products were available. Pair the forecast with inventory on hand, inbound deliveries, replenishment lead times and remaining shelf life to assess the trade-off between availability and food waste.

## Key results

The historical panel spans **97 days** from March 28 through July 2, 2024. Each of **50,000 store–product combinations** contributes one record per day, giving **4,850,000 historical observations**.

The backtest covers **five rolling evaluation weeks**. Each Wednesday, every model forecasts all 50,000 combinations over a **seven-day horizon**. That gives 350,000 store–product days per week and **1,750,000 evaluated observations** shared by all four models.

| Forecast method | WAPE | Signed bias | Relative WAPE reduction vs. four-week average |
| --- | ---: | ---: | ---: |
| Previous-week forecast | 42.193% | −2.504% | −8.17% |
| Four-week weekday average | 39.007% | −4.776% | Reference |
| In-stock historical average | 40.740% | −3.015% | −4.44% |
| **Gradient boosting** | **35.548%** | **−1.045%** | **+8.87%** |

The [all-weeks scores](output/scores.csv) pool errors across observations. Relative changes use the [daily aggregates](output/forecast.csv) before score rounding. Negative reductions indicate higher error. Gradient boosting lowered WAPE by **3.459 percentage points** against the reference and had the lowest WAPE in each week.

## Interactive dashboard

1. Open [Gleaminary-Forecast.html](output/Gleaminary-Forecast.html) on GitHub and choose **Download raw file**. With a local checkout, use the file in `output/` directly.
2. Open the saved HTML in a browser. The data and scripts are embedded. Only external source links require internet access.
3. In **Forecast review**, select a week, stockout group and model to compare daily totals, WAPE and bias. **Inspect June 19 miss** restores the full population for that week and selects gradient boosting.
4. Use **Export daily scores** to save the filtered rows for **all four models**. In **Stockout investigation**, compare two selected Tuesday sales declines, one with 12 recorded stockout hours and one with none.

## System architecture

The diagram shows the local workflow implemented in [build.py](build.py). The dashboard calculates filtered metrics from embedded aggregates independently of the SQL summary.

```mermaid
flowchart TD
    A["FreshRetailNet-50K train and eval Parquet"] --> B["Download missing files and verify SHA-256"]
    B --> C["Read five fields and validate the daily panel"]
    C --> D["Build trailing 28-day features at each origin"]
    D --> E["Three weekday baselines"]
    D --> F["Fit gradient boosting once on four training weeks"]
    D --> G["Predict with frozen model and refreshed features"]
    F --> G
    E --> H["Score five weekly forecasts by store, product and day"]
    G --> H
    C --> I["Observed sales and realized outage groups"]
    I --> H
    H --> J["Aggregate by week, day, outage and model"]
    J --> K["forecast.csv"]
    J --> L["SQLite forecast table"]
    L --> M["score.sql aggregates by week and across weeks"]
    M --> N["scores.csv"]
    J --> O["Standalone HTML dashboard"]
    P["template.html and two selected cases"] --> O
```

## Dataset

Yangyang Wang et al. (2025) published [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [research paper](https://arxiv.org/abs/2505.16319) describes the dataset and censored demand. Gleaminary selected fields and examples, engineered features, fitted the model and produced the forecasts, aggregates and dashboard. No endorsement is implied.

Store and product identifiers are anonymized. Sales are quantities scaled by a common coefficient. The normalized values support comparisons within this dataset but cannot directly determine case quantities or revenue. Stockout hours count time out of stock between 06:00 and 22:00. A zero count says nothing about availability outside that window.

## Forecasting methodology

### Four approaches

Every Wednesday origin marks the first day of a seven-day forecast. All seven predictions use the same preceding 28 days. For example, the June 19 forecast uses May 22 through June 18, even for its final target on June 25.

| Model label in the outputs | How the forecast is made |
| --- | --- |
| `Last week` | Repeat sales from the matching weekday one week earlier. |
| `4-week average` | Average the four preceding observations for that weekday. |
| `In-stock average` | Average matching weekdays with zero recorded stockout hours. Fall back to all four if none qualify. |
| `Gradient boosting` | Predict scaled sales from ten sales, availability and calendar features, then convert back to normalized sales. |

### Training and prediction

- NumPy samples 10,000 series without replacement using seed 27. The same series supply four training weeks beginning May 1, 8, 15 and 22, 2024. Targets span May 1–28, giving 280,000 training examples.
- For each series and origin, the scale is mean daily sales over the prior 28 days plus 0.1. The pipeline divides five features by this scale — the three baseline values, the last seven days' mean and the 28-day standard deviation. The other five inputs are the scale itself, three historical stockout features and the day offset. The [feature definitions](docs/data-dictionary.md#model-inputs) give the exact order.
- Scikit-learn's `HistGradientBoostingRegressor` fits sales divided by scale, with scale as the sample weight. The explicit settings are `max_iter=75`, `max_leaf_nodes=20`, `learning_rate=0.09`, `random_state=27` and `early_stopping=False`. Predictions are multiplied by scale and clipped at zero from below.

### Rolling evaluation

Time-based backtesting preserves the sequence of a weekly planning decision. A random split could let later observations inform earlier forecasts. The fitted parameters remain frozen. Each Wednesday, the pipeline refreshes features using only completed days, including earlier evaluation weeks as they become available.

| Forecast origin in 2024 | Target dates, inclusive | Source of actuals |
| --- | --- | --- |
| May 29 | May 29 – June 4 | `train` |
| June 5 | June 5–11 | `train` |
| June 12 | June 12–18 | `train` |
| June 19 | June 19–25 | `train` |
| June 26 | June 26 – July 2 | `eval` |

Future sales and outages never enter the features. Weather and discounts are unused. Target-day stockout hours group results **after prediction**. Membership can change daily. The two dashboard cases were selected after evaluation for illustration.

## Evaluation metrics

For one model and a common set of store–product days, let $y_i$ be recorded sales and $f_i$ the forecast. Each observation contributes once. Training weights do not apply to scoring.

**Weighted absolute percentage error (WAPE)** measures absolute error relative to total sales. Lower is better.

$$
\mathrm{WAPE} = 100 \times \frac{\sum_i |f_i-y_i|}{\sum_i y_i}
$$

**Signed forecast bias** measures the net shortfall or excess. Negative values mean underforecasting. Positive values mean overforecasting. Overestimates at some stores can cancel shortfalls at others, so near-zero bias can coexist with substantial WAPE.

$$
\mathrm{Bias} = 100 \times \frac{\sum_i (f_i-y_i)}{\sum_i y_i}
$$

**Relative error reduction** compares model WAPE $W_m$ with reference WAPE $W_b$ on the same observations. Positive values indicate improvement.

$$
\mathrm{Reduction} = 100 \times \frac{W_b-W_m}{W_b}
$$

All three results are percentages. A zero denominator makes the corresponding metric undefined. Sum absolute errors computed at the store–product–day level before dividing. Averaging daily percentages or taking the absolute difference of totals changes the metric.

## Business insights

| Observed evidence | What to investigate before acting |
| --- | --- |
| All four methods underforecast June 19–25. Gradient boosting had **−9.598% bias**, about **9.6% below recorded sales**, despite the week's lowest WAPE. | If supply followed the forecast closely, stores could face shortages. Check orders, promotion timing and inbound stock before changing production. The scores alone cannot establish a cause. |
| Across all weeks, gradient boosting had **−14.877% bias** on days with 1–3 stockout hours and **+7.276%** on days with 4+ hours. | The product and store mix differs across groups. Compare the same items and weekdays against hourly availability before interpreting a gap as lost demand. |
| The in-stock average had higher WAPE than the four-week average. | One hypothesis is that excluding stockout days removes busy days disproportionately. Test that hypothesis on comparable histories before using the filtered average for replenishment. |

## Technology stack

| Technology | Role |
| --- | --- |
| Python 3.12 | Orchestrates downloads, checksums, modeling and file generation. |
| Pandas and PyArrow | Read selected Parquet fields, validate and sort the panel, and write reporting tables. |
| NumPy | Samples series and computes historical windows, forecasts and errors. |
| scikit-learn | Fits and applies histogram-based gradient boosting. |
| SQLite and SQL | Store the aggregate fact table and calculate weekly and pooled scores. |
| HTML, CSS and JavaScript | Render the offline dashboard, charts, filters and CSV export. |
| DAX | Defines Power BI measures for WAPE and signed bias. |
| Playwright and Chromium | Run optional dashboard checks. |

## Repository structure

| Tracked path | Purpose |
| --- | --- |
| [README.md](README.md), [AGENTS.md](AGENTS.md), [docs/data-dictionary.md](docs/data-dictionary.md) | Project guide, engineering standards and field definitions |
| [build.py](build.py), [requirements.txt](requirements.txt), [.gitignore](.gitignore) | Pipeline, pinned dependencies and local file exclusions |
| [warehouse/](warehouse/), [warehouse_tests/](warehouse_tests/), [Power BI model](docs/power-bi-model.md) | Local dimensional warehouse, fixture tests and import guide |
| [score.sql](score.sql), [measures.dax](measures.dax) | SQL benchmark and Power BI calculations |
| [template.html](template.html), [test_browser.py](test_browser.py) | Dashboard source and browser checks |
| [tests/](tests/), [.github/workflows/](.github/workflows/) | Analytical tests, automatic CI and manual full validation |
| [output/forecast.csv](output/forecast.csv), [output/scores.csv](output/scores.csv), [output/Gleaminary-Forecast.html](output/Gleaminary-Forecast.html) | Generated reports included in the repository |

The local environment `.venv/`, cached inputs `raw/train.parquet` and `raw/eval.parquet`, and generated database `output/forecast.sqlite` are ignored by Git.

## Installation and reproduction

From the repository root in Windows PowerShell, use Python 3.12 to create a local environment. If the Windows launcher cannot find 3.12, verify `python --version` reports 3.12 and use `python -m venv .venv` for the first command.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build.py
Start-Process -FilePath .\output\Gleaminary-Forecast.html
```

The first build needs internet access to download [both Parquet files](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/tree/main/data) (about 115 MB). The script downloads only missing files and verifies both SHA-256 digests on every run. Investigate a mismatch before replacing a file or changing a digest. Keep Python assertions enabled. Once packages and inputs are available, the build runs offline and rewrites the CSVs, SQLite table and HTML.

## Testing and continuous integration

Run the lightweight checks from the repository root with the Python 3.12 environment above. For a new test environment, the first two lines select and install just the NumPy version pinned in `requirements.txt`. Skip them if the pipeline dependencies are already installed.

```powershell
$numpy = Get-Content .\requirements.txt | Where-Object { $_ -match '^numpy==' }
.\.venv\Scripts\python.exe -m pip install $numpy
.\.venv\Scripts\python.exe -m compileall -q build.py test_browser.py tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The [test suite](tests/) checks CSV schemas, dates, observation counts, shared actuals and benchmark values. Synthetic cases exercise metric definitions, invalid records and leakage at the forecast origin. The suite runs [score.sql](score.sql) in memory and reconciles all 24 scores and 420 daily aggregates with the dashboard's embedded JSON.

| GitHub Actions workflow | Trigger | Scope |
| --- | --- | --- |
| [Forecast CI](.github/workflows/ci.yml) | Pull requests targeting `main`, pushes to `main` and manual runs | Checks syntax and runs the lightweight suite using the tracked reports. No raw data download or model fitting. |
| [Full forecast validation](.github/workflows/full-validation.yml) | Manual dispatch only | Installs the pipeline dependencies, preserves the reference reports on the runner, runs the full backtest and tests the regenerated reports. Compares counts and published scores exactly and daily quantities within 0.000001 normalized units. No results are committed or uploaded. |

The lightweight tests import the shared feature and prediction functions from `build.py` without downloading data or fitting a model. They use synthetic histories and a stub predictor. Neither workflow exercises the separate warehouse, Power BI, Excel or browser interactions. The [benchmark expectations](tests/test_reporting.py) apply to the current data and model. Review any changes alongside the regenerated reports.

### Optional browser checks

Playwright and its Chromium binary are separate from the pipeline dependencies. With the generated reports in place, run the following in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe test_browser.py
```

The script accepts `CHROME_BIN` for a browser executable. It checks page width at five viewport sizes, WAPE against the score file, the June 19 shortcut, outage filters and export length.

## Local dimensional warehouse

Use the [Power BI model guide](docs/power-bi-model.md) for store, product and category analysis. With the pinned environment and both verified Parquet inputs already available in `raw/`, regenerate the warehouse offline from the repository root.

```powershell
.\.venv\Scripts\python.exe -m warehouse.build_warehouse
```

The builder shares the frozen backtest and leaves the tracked reports unchanged. It publishes five dimensions, 4,850,000 sales rows and 7,000,000 model predictions as compressed Parquet in Git-ignored `output/powerbi/` after reconciling all 420 daily aggregates and 24 scores. Check `manifest.json` and `quality-report.json` before refreshing. Use FactSales for history and filter FactForecast to one model per calculation.

Run the separate synthetic warehouse suite with the pipeline dependencies. No raw inputs are needed for these tests.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s warehouse_tests -v
```

## Power BI and Excel integration

Import [forecast.csv](output/forecast.csv) as UTF-8, comma-delimited data. **Select one model before summing actuals or observation counts.** Each model repeats the same sales and counts, so an unfiltered total quadruples both.

- **Power BI** — Name the table `forecast`. Create `WAPE` and `Forecast Bias` separately from [measures.dax](measures.dax) and format as percentages. Each divides a summed error by summed actuals and returns blank unless one model is in context. Use a single-select model slicer for totals or a model axis for comparisons.
- **Excel** — Use **Data → From Text/CSV**. Put models on PivotTable rows and sum `abs_error`, `error` and `actual`. Divide each error sum by the actual sum outside the pivot, format as percentages and disable grand totals across models.
- **Reconciliation** — With all outage groups selected, compare full weeks and the pooled result to [scores.csv](output/scores.csv). Its percentage values are already multiplied by 100. Keep the summary separate from the daily facts.

The Power BI semantic model, Power BI dashboard and advanced Excel workbook are planned deliverables.

## Limitations

- The 97-day panel covers little seasonality. Five evaluation weeks cannot establish performance across annual peaks. Preliminary baseline results had already been examined, so this is an exploratory historical evaluation.
- Fitting uses 10,000 of the 50,000 series. The evaluation includes sampled series and does not isolate performance on unseen products or locations.
- Anonymized identifiers and normalized quantities limit operational interpretation. Stockouts censor sales, so a model can improve its sales forecast by anticipating supply constraints. The data do not establish lost orders.
- The reports contain aggregate results and two illustrative cases. There is no production deployment or live replenishment integration. Effects on service levels, waste and financial performance remain unvalidated.

## Roadmap

All items below are planned.

1. Extend testing to raw input validation, training target boundaries and automated browser interaction checks in CI.
2. Automate the data pipeline with versioned inputs and dated forecast snapshots. Extend evaluation across seasons and segment demand by sales volume and variability.
3. Build a Power BI semantic model and dashboard, advanced Excel reporting and a Gleaminary website integration.
4. Evaluate stockout-adjusted demand estimation and prediction intervals. Test recovery on masked in-stock periods and validate against independent inventory and order records.
5. Simulate inventory and replenishment policies with lead times, shelf life, service levels and perishable waste. Evaluate AI-assisted exception reports with planner review.

## Author

**Deva Penumaka** · [Portfolio](https://gleaminary.com) · [GitHub](https://github.com/deva-penumaka) · [LinkedIn](https://www.linkedin.com/in/deva-penumaka/)
