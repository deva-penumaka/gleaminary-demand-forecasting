"""Write one row group per date (and model), in sorted pair order."""
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from build import DATES, KEYS, availability_keys, forecasts, histories
from .dimensions import date_key

DAYS = [date.fromisoformat(stamp) for stamp in DATES]


def pair_keys(df):
    pairs = df.iloc[::len(DAYS)][KEYS]
    return {"StoreKey": pairs.store_id.to_numpy(dtype="int32") + 1,
            "ProductKey": pairs.product_id.to_numpy(dtype="int32") + 1}


def sales_day(day, pairs, actual, hours, discount, activity):
    return pa.table({
        "DateKey": np.full(len(actual), date_key(day), dtype="int32"),
        **pairs,
        "AvailabilityKey": availability_keys(hours),
        "ActualSales": actual,
        "StockoutHours": hours.astype("int8"),
        "DiscountRaw": discount,
        "ActivityFlag": activity.astype(bool),
    })


def forecast_day(day, origin, pairs, model, actual, hours, prediction):
    error = prediction - actual
    return pa.table({
        "DateKey": np.full(len(actual), date_key(day), dtype="int32"),
        **pairs,
        "ModelKey": np.full(len(actual), model, dtype="int8"),
        "AvailabilityKey": availability_keys(hours),
        "ForecastOriginDateKey": np.full(len(actual), date_key(origin), dtype="int32"),
        "ForecastHorizonDay": np.full(len(actual), (day - origin).days + 1, dtype="int8"),
        "ActualSales": actual,
        "ForecastSales": prediction,
        "SignedError": error,
        "AbsoluteError": np.abs(error),
    })


def forecast_batches(pairs, sales, hours):
    for t, predictions in forecasts(sales, hours):
        for offset in range(7):
            i = t + offset
            for key, prediction in enumerate(predictions, 1):
                yield forecast_day(DAYS[i], DAYS[t], pairs, key, sales[:, i], hours[:, i],
                                   prediction[:, offset])


def write_batches(path, batches):
    first = next(batches)
    with pq.ParquetWriter(path, first.schema, compression="zstd") as writer:
        writer.write_table(first)
        for table in batches:
            writer.write_table(table)


def write_facts(folder, df, pairs):
    sales, hours = histories(df)
    discount = df.discount.to_numpy().reshape(sales.shape)
    activity = df.activity_flag.to_numpy().reshape(sales.shape)
    batches = (sales_day(day, pairs, sales[:, i], hours[:, i], discount[:, i], activity[:, i])
               for i, day in enumerate(DAYS))
    write_batches(folder / "FactSales.parquet", batches)
    write_batches(folder / "FactForecast.parquet", forecast_batches(pairs, sales, hours))
