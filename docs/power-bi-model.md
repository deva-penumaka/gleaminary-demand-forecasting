# Power BI model for recorded sales and forecast accuracy

Use this model to compare forecast errors by store, category, weekday and realized availability. For example, filter to the June 19 evaluation week and check whether underforecasting is concentrated in a category or outage group. Sales are normalized. An outage can censor sales, and a forecast miss alone cannot establish lost demand, financial impact or service improvement.

## Build and refresh

From the repository root in PowerShell, use the existing Python 3.12 environment with [pinned dependencies](../requirements.txt), both verified files in `raw/` and the tracked [daily](../output/forecast.csv) and [score](../output/scores.csv) references.

```powershell
.\.venv\Scripts\python.exe -m warehouse.build_warehouse
```

The [builder](../warehouse/build_warehouse.py) reads local inputs only. It shares the [historical backtest](../build.py) with the dashboard. It fits once on the same 10,000 series sampled with seed 27 and refreshes the preceding 28 days at each Wednesday origin. Each prediction uses only completed history. Realized outages are assigned after prediction.

1. Close readers that lock the generated files. Run the command and check for a successful exit. Confirm the timestamp and `quality` in `output/powerbi/manifest.json` and `status` in `quality-report.json`. A failed run can leave an older successful build in place.
2. In Power BI Desktop, import each of the seven local Parquet files separately. Use the file stems as table names. Exclude JSON and temporary folders. Verify column types and remove any automatically inferred relationships before applying the model below.
3. After subsequent successful builds, refresh all seven queries together. Keep the same local paths or update the data source settings if the checkout moves.
4. For Excel, use Power Query where Parquet import is available. Load the facts into the Data Model and build PivotTables using the dimensions. Both facts exceed a worksheet's row capacity. The [aggregate CSV workflow](../README.md#power-bi-and-excel-integration) remains available.

## Two facts with shared dimensions

```mermaid
erDiagram
    DimDate ||--o{ FactSales : DateKey
    DimDate ||--o{ FactForecast : DateKey
    DimProduct ||--o{ FactSales : ProductKey
    DimProduct ||--o{ FactForecast : ProductKey
    DimStore ||--o{ FactSales : StoreKey
    DimStore ||--o{ FactForecast : StoreKey
    DimAvailability ||--o{ FactSales : AvailabilityKey
    DimAvailability ||--o{ FactForecast : AvailabilityKey
    DimModel ||--o{ FactForecast : ModelKey
```

Create the nine **active, one-to-many, single-direction** relationships shown above. Match the named primary key on the dimension to the same foreign key on each fact. Filters flow from dimension to fact. Leave the facts disconnected from each other. Keep bidirectional filtering off.

| Table | Unique key | Grain and use |
| --- | --- | --- |
| DimDate | DateKey | 97 consecutive dates from March 28 through July 2, 2024. Both active date paths use the observed or target day. |
| DimProduct | ProductKey | 865 anonymized products. Drill from first to second to third category ID and then ProductLabel. |
| DimStore | StoreKey | 898 stores in 18 anonymized cities. Drill from CityLabel to StoreLabel. |
| DimAvailability | AvailabilityKey | Three groups based on observed outage hours on that day. |
| DimModel | ModelKey | Four methods with descriptions and a baseline flag. Only forecasts carry a model key. |
| FactSales | StoreKey, ProductKey, DateKey | 4,850,000 recorded store–product days. Use for historical sales, activity and availability. |
| FactForecast | StoreKey, ProductKey, DateKey, ModelKey | 7,000,000 predictions. Use for paired actuals, predictions, row-level errors and accuracy by horizon. |

**Date roles.** Mark DimDate as the date table using its unique, contiguous `Date` column. Disable automatic date hierarchies. This historical slice contains partial years. Use explicit filters for the available period. Calendar weeks start Monday. Forecast weeks start Wednesday and end Tuesday. `ForecastEvaluationWeekStart` groups the seven targets and is blank before May 29. The first target is horizon 1 and the last is 7. For example, Tuesday June 4 has a June 3 calendar week start, a May 29 origin and horizon 7. Leave `FactForecast[ForecastOriginDateKey]` disconnected for this model. Filter by the evaluation week attribute for the shared date selection.

**Types and sorting.** Map Parquet integers to Whole number, doubles to Decimal number, date32 to Date, booleans to True/False and strings to Text. Keep floating-point precision for quantities and errors. Set IDs, keys, calendar numbers, horizon and raw discount to Don't summarize. Hide technical keys and raw repeated quantities from casual aggregation. Sort MonthName by MonthNumber, DayOfWeekName by DayOfWeekNumber and both ModelName and AvailabilityLabel by their own DisplayOrder. YearMonth sorts chronologically as YYYY-MM. Sort product, store and city labels by their numeric IDs. See the [field dictionary](data-dictionary.md#local-dimensional-warehouse).

## Measures and comparison rules

Create these measures individually. Format WAPE and Forecast Bias as percentages with three decimal places. The [existing DAX file](../measures.dax) targets the smaller CSV schema.

```dax
Recorded Sales = SUM(FactSales[ActualSales])

Paired Actuals =
IF(HASONEVALUE(DimModel[ModelKey]), SUM(FactForecast[ActualSales]))

Forecast Sales =
IF(HASONEVALUE(DimModel[ModelKey]), SUM(FactForecast[ForecastSales]))

Scored Observations =
IF(HASONEVALUE(DimModel[ModelKey]), COUNTROWS(FactForecast))

WAPE =
IF(HASONEVALUE(DimModel[ModelKey]),
    DIVIDE(SUM(FactForecast[AbsoluteError]), [Paired Actuals]))

Forecast Bias =
IF(HASONEVALUE(DimModel[ModelKey]),
    DIVIDE(SUM(FactForecast[SignedError]), [Paired Actuals]))
```

- **History** uses Recorded Sales. DimModel has no path to FactSales. The full history includes 62 days before evaluation.
- **Forecast comparisons** use a single-select DimModel slicer or DimModel rows in a matrix. Each target's actual appears four times in FactForecast. Unguarded sums count it four times. The guarded measures return blank for multiple models, including grand totals. For a horizon filter, always use Paired Actuals because horizon filters only FactForecast.
- **Matched dates** use `DimDate[IsEvaluationPeriod] = TRUE` or a specific ForecastEvaluationWeekStart. Apply shared store, product and outage filters. With one model and every horizon included, Recorded Sales and Paired Actuals should agree. Expect 50,000 observations per complete day, 350,000 per full week and 1,750,000 overall per model before other filters.
- **Accuracy** uses sums of individual absolute or signed errors divided by the same model's total actuals. Negative bias means underforecasting. DIVIDE leaves a zero denominator blank. Averaging daily percentages or taking the absolute difference of totals changes the result.

## Validation and recovery

The build checks both SHA-256 hashes, panel completeness, numeric bounds, category and city mappings and dimension keys. It writes Zstandard-compressed tables under an ignored temporary directory and reads them back. Each fact batch must contain the entire ordered set of unique store–product pairs for its date and model. The validator checks foreign keys, fields, actuals, availability, origin, horizon and both errors.

The quality report includes discount exceptions, daily maximum differences and all recomputed scores. Every one of the 420 daily keys and counts must match. Quantity differences may be at most 0.000001 normalized units per aggregate. [score.sql](../score.sql) runs in memory on the new aggregates. All 20 weekly and four pooled scores must match exactly at three decimal places.

The manifest records input hashes, model settings, dates, packages, table sizes, generation and validation time and process peak working set where available.

### Windows permissions and publication

Run the build from the ordinary Windows account used for Power BI Desktop. The builder creates a unique `output/.powerbi-build-<uuid>/` directory directly under `output/` with standard directory creation. It fails on a name collision. This lets Windows apply the parent's inheritable access rules to the directory and its files. A private temporary directory can restrict access to the creating account, administrators and SYSTEM, and those restrictions can survive a rename. The builder never edits permissions or takes ownership.

The builder validates the staged files before renaming the complete directory to `output/powerbi/`. A validation failure leaves the live warehouse untouched. For a refresh, the builder checks the existing file names, renames the current directory to `.powerbi-previous-<uuid>/`, then renames the validated directory into place. If the second rename fails, it attempts to restore the previous directory. Successful replacement removes the previous copy. Separate `.powerbi-backup-*` archives are left alone.

Each same-volume rename is atomic. The two renames can briefly leave the live path absent, so avoid concurrent builds and refreshes. After an interruption, preserve any recovery directories and rerun the build before refreshing. Import only the files in `output/powerbi/`. Verify access from the Power BI account after a successful run.

```powershell
Get-ChildItem -LiteralPath .\output\powerbi -File
Get-Content -LiteralPath .\output\powerbi\manifest.json -Raw | ConvertFrom-Json | Select-Object built_utc, quality
Get-Content -LiteralPath .\output\powerbi\quality-report.json -Raw | ConvertFrom-Json | Select-Object status
```

## Source and scope

Yangyang Wang et al. (2025), [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), [paper](https://arxiv.org/abs/2505.16319), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Gleaminary selected and reshaped anonymized fields, engineered features and added historical predictions, errors and validation summaries. No endorsement is implied. The Power BI report and Excel workbook remain planned deliverables.
