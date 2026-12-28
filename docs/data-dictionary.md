# Data dictionary

[Project overview](../README.md) · [Pipeline](../build.py) · [Reporting rules](#aggregation-and-reconciliation)

The pipeline predicts **recorded daily sales**. All sales, forecasts and errors use the source's normalized quantity scale unless a ratio is specified. The published reports aggregate observations before export.

| Data | One row represents | Current size |
| --- | --- | ---: |
| Combined Parquet inputs | Store × product × calendar day | 4,850,000 |
| Training matrix | Sampled store–product pair × origin × target day offset | 280,000 |
| Evaluation observations | Store–product pair × target day, shared across methods | 1,750,000 |
| [forecast.csv](../output/forecast.csv) and SQLite `forecast` | Week × day × realized outage group × model | 420 |
| [scores.csv](../output/scores.csv) | Period × model, including a pooled period | 24 |

## Source fields

Yangyang Wang et al. (2025), [FreshRetailNet-50K dataset and schema](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), [research paper](https://arxiv.org/abs/2505.16319), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Gleaminary selected five fields, generated predictors and forecasts, aggregated scores and selected examples. No endorsement is implied.

The reporting build reads the same five fields from `raw/train.parquet` (4,500,000 rows) and `raw/eval.parquet` (350,000 rows). The source split is separate from the model fitting window. The final seven days come from `eval`. Types below follow the published schema. The [local dimensional warehouse](#local-dimensional-warehouse) reads extra attributes for analysis.

| Field | Source type | Meaning and use | Limitation |
| --- | --- | --- | --- |
| `store_id` | int64 | Anonymized store identifier, first series key | Categorical identifier. No geographic meaning can be inferred from its magnitude. |
| `product_id` | int64 | Anonymized product identifier, second series key | Identifies a series only together with the store. No product name or pack size. |
| `dt` | string | Calendar date in `YYYY-MM-DD`, used to order each series | Daily resolution. No time of sale. |
| `sale_amount` | float64 | Daily quantity multiplied by the source's global normalization coefficient. Supplies histories and actuals. | Stockouts may censor sales. Physical units, revenue and unmet demand cannot be read from this field. |
| `stock_hour6_22_cnt` | int32 | Recorded out-of-stock hours between 06:00 and 22:00, from 0 to 16 | Gives duration within the window. Timing, lost quantities and availability outside the window are unknown. |

[build.py](../build.py) verifies each file's SHA-256 digest and checks for missing values, duplicate store–product–date keys, the expected date set, 97 rows per pair, total row count, stockout bounds and finite nonnegative sales. Sorting by the three keys aligns the sales and outage arrays to March 28 – July 2, 2024. Store and product IDs are keys only.

## Model inputs

For a Wednesday origin at index `t`, `inputs(sales, hours, t, idx)` selects the prior 28 days using the half-open slice `[t-28, t)`. The sales array `a` and outage array `b` each have four weeks by seven days per series. Day offset `j` runs from 0 (Wednesday) to 6 (Tuesday). A matching weekday means column `j` across these four weeks.

The matrix has **ten numeric columns** in the following order. These names describe expressions in the code. The columns have no exported headers. NumPy stacks the features as floating-point values.

| Position and expression | Type and unit | Derivation | Interpretation and limits |
| --- | --- | --- | --- |
| 1. `a[:, -1, j] / scale` | Float, ratio | Previous week's matching weekday sales divided by scale | One observation, potentially affected by a stockout. |
| 2. `avg[:, j] / scale` | Float, ratio | Mean sales for all four matching weekdays divided by scale | Includes days with outages. |
| 3. `adj[:, j] / scale` | Float, ratio | Mean sales over matching weekdays where `b == 0`, divided by scale | Falls back to column 2 if none qualify. Eligible days may be atypical. |
| 4. `a[:, -1].mean(1) / scale` | Float, ratio | Mean daily sales over the last seven days divided by scale | Same for all seven targets. Includes all weekdays. |
| 5. `a.std((1, 2)) / scale` | Float, ratio | Population standard deviation of all 28 sales values divided by scale | Captures variation including availability effects. No weekday adjustment. |
| 6. `scale` | Float, normalized sales | Mean of all 28 daily sales plus 0.1 | Constant per pair and origin. The offset keeps zero histories divisible and affects low-volume ratios. |
| 7. `b.mean(1)[:, j]` | Float, hours per day | Mean outage duration over four matching weekdays | Does not reveal the time of day. |
| 8. `b[:, -1, j]` | Float, hours | Outage count on the prior matching weekday | One historical day only. |
| 9. `b.mean((1, 2))` | Float, hours per day | Mean outage duration across the 28 days | Repeated across targets. Can obscure weekday differences. |
| 10. `np.arange(7)` | Integer-valued float, days | Zero-based horizon offset `j` | With Wednesday origins, weekday and lead time coincide. |

### Targets, predictions and errors

The following values exist in memory at the store–product–target day level. The training sample uses the same 10,000 pairs at four origins with seven targets each. Evaluation covers all 50,000 pairs at five later origins.

| Code value | Type and unit | Source or derivation | Scope and limitation |
| --- | --- | --- | --- |
| `yy` | Float, ratio | Training target sales divided by historical scale | Includes censored sales. Used only for fitting. |
| `ww` | Float, normalized sales | Scale supplied as `sample_weight` | Larger scales receive more fitting weight. No extra scoring weight. |
| `pred` | Four float arrays, normalized sales | Previous weekday match, four-match mean, in-stock mean and `max(0, model.predict(x) * scale)` | The first three use unscaled values from the feature calculations. All four are point forecasts. |
| `y` | Float, normalized sales | Observed `sale_amount` on target day | Shared across models. |
| `h` | Integer, hours | Target-day `stock_hour6_22_cnt` | Used retrospectively for grouping, never as a predictor for that day. |
| `delta` | Float, normalized sales | One model's prediction minus `y` | Signed. Take the absolute value before aggregating to retain the magnitude of every miss. |

## Local dimensional warehouse

The [warehouse](../warehouse/) derives two facts and five dimensions from the verified inputs and shared predictions. See the [Power BI model](power-bi-model.md) for relationships, refresh steps and DAX.

### Profile of the pinned inputs

Both files have the same 19 fields. Train spans March 28 – June 25, 2024 (90 dates) and eval spans June 26 – July 2 (7 dates). Both contain the same 50,000 store–product pairs. Profiling found no nulls in any column or list element and no non-finite floating-point values. Recorded normalized sales range from 0 to 49.9. Outage counts cover 0 through 16 hours.

| Additional source fields | Arrow type | Profile and treatment |
| --- | --- | --- |
| `city_id`, `management_group_id` | int64 | 18 cities and 7 management groups. Each of 898 stores maps to one city. Management group is omitted. |
| `first_category_id`, `second_category_id`, `third_category_id` | int64 | 32, 84 and 233 distinct IDs. Each of 865 products has one path. Each lower category has one parent. |
| `holiday_flag`, `activity_flag` | int32 | Both binary. Holiday is constant per date (33 flagged dates). Activity is retained at source row grain (1,818,285 flagged rows). No event names inferred. |
| `discount` | float64 | 2,773 distinct values, range 0–1.088. Train has 16,039 zeros and 34 above one. Eval has 1,300 zeros and none above one. |
| `hours_sale`, `hours_stock_status` | list of float64, list of int64 | Hourly lists omitted from the daily model. |
| `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level` | float64 | Constant within each store–date but can vary within city–date. Omitted because the units and interpretation have not been verified. |

DiscountRaw preserves all **17,339 zeros and 34 values above one** without clipping. The meaning of zero, the reference price and the interpretation of values above one are uncertain. Avoid converting the field to a percentage saved or using it to infer revenue. No additional source fields enter the forecasting features.

### Column reference

| Table | Fields | Definition |
| --- | --- | --- |
| DimDate | DateKey, Date | Integer YYYYMMDD and date32 calendar day. |
| DimDate | Year, Quarter, MonthNumber, MonthName, YearMonth, DayOfMonth | Calendar year, quarter 1–4, month 1–12, full name, YYYY-MM text and calendar day number. |
| DimDate | DayOfWeekNumber, DayOfWeekName, WeekStartDate, ISOWeekNumber, IsWeekend | Monday 1 through Sunday 7, day name, Monday date, ISO week and Saturday/Sunday flag. |
| DimDate | HolidayFlag, IsEvaluationPeriod, ForecastEvaluationWeekStart | Source holiday indicator, May 29 – July 2 inclusive flag and Wednesday origin date. Only the last field is nullable, on the 62 earlier dates. |
| DimProduct | ProductKey, ProductID, ProductLabel, FirstCategoryID, SecondCategoryID, ThirdCategoryID | Source ID plus one, original ID, “Product” with original ID and three original category levels. |
| DimStore | StoreKey, StoreID, CityID, StoreLabel, CityLabel | Store ID plus one, original IDs and anonymized “Store” and “City” labels with those IDs. |
| DimModel | ModelKey, ModelName, ModelFamily, IsBaseline, DisplayOrder, Description | Keys and order 1 Last week, 2 4-week average, 3 In-stock average, 4 Gradient boosting. Family groups methods, the first three are baselines, and descriptions summarize the methods. |
| DimAvailability | AvailabilityKey, AvailabilityLabel, DisplayOrder | Keys and order 1 No recorded outage, 2 1–3 hours, 3 4+ hours. Based on the realized day. |
| Both facts | DateKey, StoreKey, ProductKey, AvailabilityKey, ActualSales | Calendar or target date and conformed keys, with float64 recorded normalized sales. The first three identify each FactSales row. |
| FactSales | StockoutHours, DiscountRaw, ActivityFlag | Daily 06:00–22:00 outage count, unchanged float64 discount and boolean source activity. |
| FactForecast | ModelKey, ForecastOriginDateKey, ForecastHorizonDay | Model completes the target date, store and product key. Origin is integer YYYYMMDD. Horizon is target minus origin in days plus one (1–7). |
| FactForecast | ForecastSales, SignedError, AbsoluteError | Float64 prediction, prediction minus actual and its absolute value, all before aggregation. ActualSales repeats once per model. |

Store, product and date keys use int32. Model and availability keys in facts, hours and horizon use int8. Other integer dimension fields use int64. Flags are boolean, dates are date32 and labels are text.

## Daily reporting facts

[forecast.csv](../output/forecast.csv) and the local `forecast` table in `output/forecast.sqlite` contain 5 weeks × 7 days × 3 outage groups × 4 models. The first four fields together identify one row. CSV types are suggested import types. SQLite stores dates and labels as text, counts as integers and quantities as real numbers. CSV quantities have eight decimal places.

| Field | Import type | Meaning and derivation | Aggregation and limits |
| --- | --- | --- | --- |
| `week` | Date | Wednesday forecast origin, formatted `YYYY-MM-DD` | Group by this date. Calendar weeks starting Monday split forecast horizons. |
| `day` | Date | Target date from `week` through six days later | Represents a day within one forecast window. |
| `outage` | Text | `No recorded outage` for 0 hours, `1–3 hours` for 1 to 3, `4+ hours` for 4 to 16 | Mutually exclusive per observation. Group membership varies daily. |
| `model` | Text | `Last week`, `4-week average`, `In-stock average` or `Gradient boosting` | Alternative forecasts for identical actuals. Filter or group by model. |
| `rows_scored` | Whole number | Number of store–product days matching the group | Sum within a model. A series can contribute once per date. |
| `actual` | Decimal | Sum of `y` in normalized sales | Repeated for each model. Denominator for both metrics. |
| `forecast` | Decimal | Sum of the model's predictions in normalized sales | Add across disjoint groups within one model. |
| `abs_error` | Decimal | Sum of absolute values of `delta` in normalized sales | WAPE numerator. Cannot be recovered from aggregate forecast and actual totals. |
| `error` | Decimal | Sum of `delta` in normalized sales | Bias numerator. Equals forecast minus actual within rounding. Opposing errors can cancel. |

## Score summary

[score.sql](../score.sql) summarizes the SQLite facts across all outage groups. [scores.csv](../output/scores.csv) contains six periods for each model. Metric fields are rounded to three decimal places and already multiplied by 100, so 1 means 1%.

| Field | Import type | Source or derivation | Use and limitations |
| --- | --- | --- | --- |
| `period` | Text | Week start in ISO format or `All weeks` | Pooled and weekly rows overlap. Select one period for each comparison. |
| `model` | Text | Model label from the facts | Compare models within the same period. |
| `wape_pct` | Decimal, percent | `100 × SUM(abs_error) / SUM(actual)` | Lower is better. Undefined for zero total actuals. |
| `bias_pct` | Decimal, percent | `100 × SUM(error) / SUM(actual)` | Negative means underforecasting. Undefined for zero total actuals. |

## Dashboard data

[template.html](../template.html) receives an embedded object in the [standalone dashboard](../output/Gleaminary-Forecast.html). Its daily export, `forecast-selection.csv`, uses the nine fact fields in the same order. The week and outage filters apply to the export. The model selection changes the display while the export retains every model.

| Field | Type | Content and derivation | Limitation |
| --- | --- | --- | --- |
| `rows` | Array of rows | Daily facts rounded to eight decimal places | Aggregate grain. No store or product breakdown. |
| `names` | Array of strings | Model labels in prediction order | Use this order to interpret case forecasts. |
| `cases` | Array of objects | Two pairs selected after evaluation for a July 2 sales decline relative to June 25 | Illustrations only. No population inference. |
| `cases[].pair` | Two integers | Store ID followed by product ID | Anonymized example identifiers. |
| `cases[].history` | Five floats | Normalized Tuesday sales, June 4 through July 2 | Includes the target observation for display. |
| `cases[].hours` | Five integers | Recorded outage hours on those Tuesdays | Cannot quantify unmet demand. |
| `cases[].forecast` | Four floats | July 2 normalized sales predictions, one per model | Single target date. |

## Aggregation and reconciliation

1. **Select one model per calculation.** Summing across all four models counts each actual and each store–product day four times. With all outage groups included, expect 50,000 observations per day, 350,000 per week and 1,750,000 overall per model.
2. **Use ratios of sums.** Sum `abs_error` for WAPE or `error` for bias and divide by summed `actual`. Use identical date and outage filters for both sums. Return blank or null for a zero denominator. Never average dates' percentages.
3. **Match the display scale.** A ratio of 0.35548 displays as 35.548%. The score file already contains 35.548 for that result. Divide score fields by 100 before applying percentage formatting.
4. **Compare like periods.** Reconcile complete weeks across all outage groups to the corresponding score rows. Reconcile the entire fact file by model to `All weeks`. Avoid joining pooled rows to daily facts.

| Tool | Recommended implementation |
| --- | --- |
| Power BI | Import daily facts as `forecast`. Create the [DAX measures](../measures.dax) separately. `HASONEVALUE` requires one model in context and `DIVIDE` handles a zero denominator. Use a model slicer for raw totals because the measures guard only the ratios. |
| Excel | Import via **Data → From Text/CSV**. Use model rows and sum the three metric inputs in a PivotTable. Divide outside the pivot with a zero-denominator check. Turn off totals across models. |
| SQL | Group by model and any desired dimensions. Use `NULLIF(SUM(actual), 0)` as the denominator. The query below returns one pooled result per model from the generated database. |

```sql
SELECT model,
       SUM(rows_scored) AS observations,
       ROUND(100.0 * SUM(abs_error) / NULLIF(SUM(actual), 0), 3) AS wape_pct,
       ROUND(100.0 * SUM(error) / NULLIF(SUM(actual), 0), 3) AS bias_pct
FROM forecast
GROUP BY model
ORDER BY wape_pct;
```
