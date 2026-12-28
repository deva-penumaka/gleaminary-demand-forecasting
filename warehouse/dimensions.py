"""Deterministic lookups for both daily facts."""
import calendar
from datetime import date, timedelta

import pandas as pd
import pyarrow as pa

from build import DATES, EVAL_ORIGINS, MODELS, OUTAGES

CATEGORIES = ["first_category_id", "second_category_id", "third_category_id"]
EXTRA = ["city_id", *CATEGORIES, "holiday_flag", "discount", "activity_flag"]
MODEL_DETAILS = [
    ("Seasonal naive", "Repeat sales from seven days earlier."),
    ("Weekday mean", "Average the previous four matching weekdays."),
    ("Weekday mean", "Use outage-free matches or all four if none qualify."),
    ("Machine learning", "Frozen histogram gradient boosting with refreshed histories."),
]


def date_key(day):
    return day.year * 10000 + day.month * 100 + day.day


def calendar_table(holidays):
    origins = [date.fromisoformat(DATES[t]) for t in EVAL_ORIGINS]
    targets = {origin + timedelta(days=j): origin for origin in origins for j in range(7)}
    rows = []
    for stamp, flag in holidays.items():
        day = date.fromisoformat(stamp)
        rows.append(dict(
            DateKey=date_key(day), Date=day, Year=day.year, Quarter=(day.month - 1) // 3 + 1,
            MonthNumber=day.month, MonthName=calendar.month_name[day.month], YearMonth=stamp[:7],
            DayOfMonth=day.day, DayOfWeekNumber=day.isoweekday(),
            DayOfWeekName=calendar.day_name[day.weekday()],
            WeekStartDate=day - timedelta(days=day.weekday()), ISOWeekNumber=day.isocalendar().week,
            IsWeekend=day.weekday() >= 5, HolidayFlag=bool(flag),
            IsEvaluationPeriod=day in targets, ForecastEvaluationWeekStart=targets.get(day),
        ))
    table = pa.Table.from_pylist(rows)
    return table.set_column(0, "DateKey", table["DateKey"].cast(pa.int32()))


def lookup(df, key, attributes):
    rows = df[[key, *attributes]].drop_duplicates().sort_values(key)
    if rows[key].duplicated().any():
        raise ValueError(f"Conflicting attributes for {key}")
    return rows.reset_index(drop=True)


def dimensions(df):
    dates = lookup(df, "dt", ["holiday_flag"])
    if not dates.holiday_flag.isin([0, 1]).all():
        raise ValueError("Invalid holiday flag")
    products = lookup(df, "product_id", CATEGORIES)
    stores = lookup(df, "store_id", ["city_id"])
    product = pd.DataFrame({
        "ProductKey": (products.product_id + 1).astype("int32"),
        "ProductID": products.product_id,
        "ProductLabel": "Product " + products.product_id.astype(str),
        "FirstCategoryID": products.first_category_id,
        "SecondCategoryID": products.second_category_id,
        "ThirdCategoryID": products.third_category_id,
    })
    store = pd.DataFrame({
        "StoreKey": (stores.store_id + 1).astype("int32"),
        "StoreID": stores.store_id, "CityID": stores.city_id,
        "StoreLabel": "Store " + stores.store_id.astype(str),
        "CityLabel": "City " + stores.city_id.astype(str),
    })
    models = [
        dict(ModelKey=i, ModelName=name, ModelFamily=family, IsBaseline=i <= 3,
             DisplayOrder=i, Description=description)
        for i, (name, (family, description)) in enumerate(zip(MODELS, MODEL_DETAILS, strict=True), 1)
    ]
    groups = [dict(AvailabilityKey=i, AvailabilityLabel=label, DisplayOrder=i)
              for i, label in enumerate(OUTAGES, 1)]
    return {
        "DimDate": calendar_table(dict(zip(dates.dt, dates.holiday_flag))),
        "DimProduct": pa.Table.from_pandas(product, preserve_index=False),
        "DimStore": pa.Table.from_pandas(store, preserve_index=False),
        "DimModel": pa.Table.from_pylist(models),
        "DimAvailability": pa.Table.from_pylist(groups),
    }
