"""Read back the staged tables and reconcile their measures before publication."""
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build import MODELS, OUTAGES
from .dimensions import date_key
from .facts import DAYS

DAILY_TOLERANCE = 1e-6
SALES_FIELDS = "DateKey StoreKey ProductKey AvailabilityKey ActualSales StockoutHours DiscountRaw ActivityFlag"
FORECAST_FIELDS = ("DateKey StoreKey ProductKey ModelKey AvailabilityKey ForecastOriginDateKey "
                   "ForecastHorizonDay ActualSales ForecastSales SignedError AbsoluteError")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_dimensions(tables, pairs):
    for name, table in tables.items():
        key = name[3:] + "Key"
        require(len(table[key].unique()) == len(table), f"Duplicate {key}")
        for field in table.column_names:
            if field != "ForecastEvaluationWeekStart":
                require(not table[field].null_count, f"Null {name}.{field}")
    for name in ("Store", "Product"):
        key = name + "Key"
        table = tables["Dim" + name]
        ids = table[key].to_numpy()
        require(np.array_equal(ids, table[name + "ID"].to_numpy() + 1), f"Incorrect {key} mapping")
        require(np.isin(pairs[key], ids).all(), f"Unknown {key}")
    require(not pd.DataFrame(pairs).duplicated().any(), "Duplicate pair")
    for name, labels in [("Model", MODELS), ("Availability", OUTAGES)]:
        table = tables["Dim" + name]
        field = "ModelName" if name == "Model" else "AvailabilityLabel"
        require(table[name + "Key"].to_pylist() == list(range(1, len(labels) + 1))
                and table[field].to_pylist() == list(labels), f"Invalid {name} mapping")
    dates = tables["DimDate"]
    require(dates["Date"].to_pylist() == DAYS, "Incomplete calendar")
    for row in dates.to_pylist():
        day = row["Date"]
        evaluated = DAYS[-35] <= day <= DAYS[-1]
        origin = day - timedelta(days=(day.weekday() - 2) % 7) if evaluated else None
        require(row["DateKey"] == date_key(day) and row["IsEvaluationPeriod"] == evaluated
                and row["ForecastEvaluationWeekStart"] == origin, f"Invalid calendar on {day}")


def check_batch(frame, fields, pairs, day):
    # Each group must equal the complete ordered set of unique source pairs.
    # With one group per expected date/model, this proves the full composite grain.
    require(list(frame) == fields.split(), f"Unexpected columns on {day}")
    require(np.isfinite(frame.to_numpy(dtype=float)).all(), f"Missing or non-finite value on {day}")
    for key, expected in pairs.items():
        require(np.array_equal(frame[key], expected), f"Incorrect {key} sequence on {day}")
    require(frame.DateKey.eq(date_key(day)).all(), f"Incorrect date on {day}")
    require(frame.ActualSales.ge(0).all(), f"Negative sales on {day}")


def check_sales(frame, pairs, day, source):
    check_batch(frame, SALES_FIELDS, pairs, day)
    for key, column in [("StoreKey", "store_id"), ("ProductKey", "product_id")]:
        require(np.array_equal(frame[key], source[column].to_numpy() + 1), f"Wrong {key} on {day}")
    h = frame.StockoutHours
    require(h.between(0, 16).all(), f"Invalid hours on {day}")
    require(frame.AvailabilityKey.eq(1 + h.gt(0).astype(int) + h.ge(4)).all(),
            f"Invalid availability on {day}")
    for field, column in [("ActualSales", "sale_amount"), ("StockoutHours", "stock_hour6_22_cnt"),
                          ("DiscountRaw", "discount"), ("ActivityFlag", "activity_flag")]:
        require(np.array_equal(frame[field], source[column]), f"Source mismatch for {field} on {day}")


def check_forecast(frame, pairs, day, model, sales):
    check_batch(frame, FORECAST_FIELDS, pairs, day)
    require(frame.ModelKey.eq(model).all(), f"Unexpected model on {day}")
    horizon = (day.weekday() - 2) % 7 + 1
    origin = day - timedelta(days=horizon - 1)
    require(DAYS[-35] <= day <= DAYS[-1] and frame.ForecastHorizonDay.eq(horizon).all()
            and frame.ForecastOriginDateKey.eq(date_key(origin)).all(), f"Invalid horizon on {day}")
    for field in ("ActualSales", "AvailabilityKey"):
        require(frame[field].equals(sales[field]), f"Different {field} on {day} for model {model}")
    require(frame.ForecastSales.ge(0).all(), f"Negative forecast on {day}")
    delta = frame.ForecastSales - frame.ActualSales
    require(frame.SignedError.eq(delta).all() and frame.AbsoluteError.eq(delta.abs()).all(),
            f"Incorrect error on {day} for model {model}")


def aggregate(frame):
    return frame.groupby("AvailabilityKey").agg(
        rows_scored=("ActualSales", "size"), actual=("ActualSales", "sum"),
        forecast=("ForecastSales", "sum"), abs_error=("AbsoluteError", "sum"),
        error=("SignedError", "sum"),
    )


def read_facts(folder, df, pairs, tables):
    rows = []
    origins = tables["DimDate"]["ForecastEvaluationWeekStart"].to_pylist()
    with pq.ParquetFile(folder / "FactSales.parquet") as sales, \
            pq.ParquetFile(folder / "FactForecast.parquet") as forecasts:
        require(sales.num_row_groups == 97 and forecasts.num_row_groups == 35 * len(MODELS),
                "Unexpected number of date or model batches")
        group = 0
        for i, day in enumerate(DAYS):
            actual = sales.read_row_group(i).to_pandas()
            check_sales(actual, pairs, day, df.iloc[i::len(DAYS)])
            if origins[i] is None:
                continue
            for key, model in enumerate(MODELS, 1):
                frame = forecasts.read_row_group(group).to_pandas()
                group += 1
                check_forecast(frame, pairs, day, key, actual)
                for outage, *totals in aggregate(frame).itertuples(name=None):
                    rows.append([origins[i].isoformat(), day.isoformat(), OUTAGES[outage-1], model, *totals])
    return pd.DataFrame(rows, columns="week day outage model rows_scored actual forecast abs_error error".split())


def compare(frame, reference, keys, expected_count, tolerance):
    actual = frame.set_index(keys, verify_integrity=True).sort_index()
    expected = pd.read_csv(reference).set_index(keys, verify_integrity=True).sort_index()
    require(len(actual) == expected_count and actual.index.equals(expected.index)
            and actual.columns.equals(expected.columns), f"Unexpected keys or schema for {reference}")
    require(np.isfinite(actual.values).all() and np.isfinite(expected.values).all(),
            f"Non-finite values for {reference}")
    diff = (actual - expected).abs()
    for field in diff:
        limit = 0 if field == "rows_scored" else tolerance
        worst = diff[field].idxmax()
        require(diff.at[worst, field] <= limit,
                f"{field} mismatch at {worst}: {actual.at[worst, field]} vs {expected.at[worst, field]}")
    return {"matched": len(frame), "max_absolute_difference": diff.max().to_dict()}


def reconcile(daily, reference):
    daily_check = compare(daily, reference / "forecast.csv", ["week", "day", "outage", "model"],
                          420, DAILY_TOLERANCE)
    weekly = daily.groupby(["week", "model"]).rows_scored.sum()
    require(len(weekly) == 20 and weekly.eq(350_000).all(), "Incorrect weekly coverage")
    with closing(sqlite3.connect(":memory:")) as db:
        daily.to_sql("forecast", db, index=False)
        scores = pd.read_sql(Path("score.sql").read_text(encoding="utf8"), db)
    score_check = compare(scores, reference / "scores.csv", ["period", "model"], 24, 0)
    return {"daily": daily_check, "daily_quantity_tolerance": DAILY_TOLERANCE,
            "scores": score_check, "recomputed_scores": scores.to_dict("records")}
