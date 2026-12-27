# Engineering guide for coding agents

Gleaminary compares seven-day forecasts of recorded fresh retail sales and investigates stockout patterns. Preserve the working offline dashboard and reproducible historical backtest.

## Before changing files

- Check the requested branch, `git status --short --branch` and the relevant diff. Work on a task branch, respect scope and preserve unrelated changes.
- Read the [project guide](README.md) and [data dictionary](docs/data-dictionary.md). Trace affected consumers before changing schemas, model labels, dates or metric definitions.
- Keep private notes, credentials, personal data and ignored local files out of searches, logs and public artifacts. Use the public anonymized inputs for the pipeline. Never attempt to identify stores or customers.
- Obtain explicit user authorization before committing, pushing, deploying or introducing paid external services.

## Environment and file ownership

- Run from the repository root with Python 3.12 and `.\.venv\Scripts\python.exe`. Keep assertions enabled. Use the pinned [requirements](requirements.txt) and document and test any necessary pin changes. Keep optional Playwright setup separate.
- [build.py](build.py) handles ingestion, modeling, scoring and report generation. Running or importing it can download inputs and overwrite outputs. Use small fixtures for isolated tests.
- Edit [template.html](template.html) for dashboard changes. Keep [score.sql](score.sql), [measures.dax](measures.dax) and the dashboard calculations consistent.
- Keep `raw/`, `.venv/` and `output/forecast.sqlite` local. Regenerate the tracked CSVs and HTML together only when the task calls for it. Never hand-edit generated reports. Review and explain any numerical changes.

## Data and forecasts

- Preserve SHA-256 verification for both inputs. Investigate mismatches before updating hashes. Check nulls, duplicate keys, dates, complete series, finite nonnegative sales and the 0–16 hour stockout range before reshaping.
- Respect each forecast origin. Use only data available before it for historical features and scaling. Keep the seven target days out of all feature windows. Use realized target outages only for retrospective analysis.
- Preserve the seeded sample, training dates, frozen fit and rolling feature refresh for benchmark comparisons. Record input versions, dependencies, seeds, parameters and evaluation dates for new experiments.
- Compute signed error as forecast minus actual and absolute error per store–product day. Within each model, divide summed errors by summed actuals. Negative bias means underforecasting. Never average WAPE or sum shared actuals across models. Leave zero-denominator ratios undefined.
- Retain attribution to Yangyang Wang et al., the dataset and paper links, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and a description of derived work. Do not imply endorsement.

## Verification and handoff

- For logic changes, test window boundaries, the in-stock fallback, prediction scaling, outage groups and aggregation. Reconcile weekly counts and pooled SQL scores with the CSVs. Check for regressions against the documented benchmark.
- For dashboard changes, run [test_browser.py](test_browser.py) with Playwright and Chromium when available. Verify offline use, filters, both cases and export. Report skipped checks and reasons.
- Keep setup instructions, field definitions and results synchronized. Label planned work and separate experimental findings from validated business outcomes. Sales errors alone cannot establish lost demand, savings or service improvements.
- For documentation changes, check Markdown, links and numerical claims without rebuilding outputs. Finish with `git diff --check`, a review of changed and untracked files, and a summary of validation and remaining risks.
