# Gleaminary | What did the shelf hide?

Open output/Gleaminary-Forecast.html in a browser. It includes all the aggregates, charts and example data. No account, server or internet is required to present. Source links need internet. This is a historical sales backtest. This project uses publicly available, anonymized retail data. All results are derived from historical backtesting and do not represent realized commercial outcomes.

## Reproduce on Windows PowerShell

From this folder, with Python 3.12 installed, run the following.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe build.py

The first run downloads about 110 MB to raw/. Two SHA-256 checks guard against partial downloads and changed inputs. If the source changes, review before updating the hashes. Run normally without Python optimization so assertions stay enabled. After the initial download the analysis can run offline. The optional browser tests use Playwright for Python with its Chromium binary. Install playwright and run python -m playwright install chromium, then python test_browser.py.

## Research question

Can a seven-day sales forecast improve on a four-week weekday average while helping a planner identify when availability warrants investigation?

- Source: Yangyang Wang et al., FreshRetailNet-50K (2025), https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Paper https://arxiv.org/abs/2505.16319 . Derived analysis, aggregations, example selection and modelling by Gleaminary. No endorsement implied.
- 4,850,000 normalized store-product-day sales records. Validate IDs, dates, panel completeness, stockout hours and sales. Recorded stockout hours refer to 06:00–22:00. Items are anonymized. Do not interpret as Canadian chicken volume, money or actual lost orders.
- Training targets May 1–28, 2024. Four weekly origins with 28 preceding days each. Same 10,000 series sampled without replacement with seed 27. 280,000 training examples. HistGradientBoostingRegressor predicts sales divided by the trailing 28-day mean plus 0.1, weighted by this scale. Multiply model output by scale, clip negatives at zero. No future availability or discounts. Equal observation weighting for evaluation.
- Frozen model, refreshed historical inputs. Forecast all seven days together for each of five non-overlapping Wednesdays from May 29 through June 26. Each origin scores 350,000 observations. Later forecasts may use earlier realized weeks. Final week is the original eval file. Earlier four weeks come from the end of the original train file. Preliminary baseline results were previously examined. This is an exploratory backtest, not a prospective trial.
- Different forecasts for the same observation share the same actual. Select ONE model before summing actuals. Compute errors first at store-product-day level, then aggregate. Underforecast produces negative bias. Do not average daily WAPE. The chart shows aggregate normalized volumes. Outage slicing uses realized availability only for post-hoc diagnosis. Group membership changes daily.
- Model performance could reflect prediction of availability constraints. In-stock-only history can overrepresent slower days. To estimate demand recovery, simulate stockouts on fully observed days, mask hourly sales after a cutoff, test recoveries against hidden sales, then validate with real inventory and customer order records. A masked experiment does not identify actual lost demand.
- No scheduled refresh, production integration, automated replenishment, LLM or live company data. For manufacturer planning, align sales with customer orders, in-transit stock, promotions, shelf life and order lead times. Validate on a longer period including holiday peaks, with lagged forecast snapshots.

## Power BI and Excel

Import output/forecast.csv as UTF-8 with comma delimiter. Each row covers a week start, day, outage segment and model. Use single-select on model. Add day and week slicers, plus a clustered bar chart by model. For WAPE and bias use measures.dax, formatted as percentages. The file also works in Excel via Data > From Text/CSV. Use a PivotTable with model rows, sum of abs_error, sum of error and sum of actual. Divide each error sum by actual outside the pivot and disable grand totals across models. Reconcile against output/scores.csv. The SQLite file includes the same fact table and score.sql provides reproducible aggregation.

## Website handoff

Use a feature branch in gleaminary-web. Copy only the generated HTML to public/lab/forecast/index.html, link to /lab/forecast/index.html from Selected work, and check the site security policy permits the embedded script on preview. If it blocks inline scripts, move the script into its own local JS file. Keep raw files outside the site and retain source credits. Review on the Surface before merging.
