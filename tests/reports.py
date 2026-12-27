"""Read reporting artifacts without importing the executable build script."""

import csv
import io
import math
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
MODELS = ("Last week", "4-week average", "In-stock average", "Gradient boosting")
OUTAGES = ("No recorded outage", "1–3 hours", "4+ hours")
FACT_COLUMNS = "week day outage model rows_scored actual forecast abs_error error".split()
SCORE_COLUMNS = "period model wape_pct bias_pct".split()

# Three independently rounded quantities enter forecast - actual - error.
# Each can be off by half a unit in the eighth decimal place.
FACT_TOLERANCE = 2e-8


class Fact(NamedTuple):
    rows_scored: int
    actual: float
    forecast: float
    abs_error: float
    error: float


def csv_rows(text, columns):
    rows = csv.reader(io.StringIO(text), strict=True)
    header = next(rows, None)
    if header != columns:
        raise ValueError(f"Expected columns {columns}, got {header}")
    for line, row in enumerate(rows, 2):
        if len(row) != len(columns) or any(not value.strip() for value in row):
            raise ValueError(f"Missing or extra fields on line {line}: {row}")
        yield row
    if rows.line_num < 2:
        raise ValueError("Empty report")


def origin(value):
    day = date.fromisoformat(value)
    if day.isoformat() != value or day.weekday() != 2:
        raise ValueError(f"Expected Wednesday origin in YYYY-MM-DD format, got {value}")
    return day


def read_facts(text):
    facts = {}
    shared = {}
    for week, day, outage, model, count, *numbers in csv_rows(text, FACT_COLUMNS):
        key = week, day, outage, model
        if key in facts:
            raise ValueError(f"Duplicate fact {key}")
        target = date.fromisoformat(day)
        if target.isoformat() != day or not 0 <= (target - origin(week)).days < 7:
            raise ValueError(f"Invalid target day for {key}")
        if model not in MODELS or outage not in OUTAGES:
            raise ValueError(f"Unknown model or outage group for {key}")
        if not count.isascii() or not count.isdecimal():
            raise ValueError(f"Invalid rows_scored for {key}: {count}")
        fact = Fact(int(count), *map(float, numbers))
        if not all(map(math.isfinite, fact[1:])):
            raise ValueError(f"Non-finite quantity for {key}")
        if min(fact.actual, fact.forecast, fact.abs_error) < 0:
            raise ValueError(f"Negative quantity for {key}")
        if fact.rows_scored == 0 and any(fact[1:]):
            raise ValueError(f"Nonzero quantities for empty group {key}")
        if abs(fact.forecast - fact.actual - fact.error) > FACT_TOLERANCE:
            raise ValueError(f"Incorrect signed error for {key}")
        if not (abs(fact.error) - FACT_TOLERANCE <= fact.abs_error
                <= fact.actual + fact.forecast + FACT_TOLERANCE):
            raise ValueError(f"Impossible absolute error for {key}")
        observed = fact.rows_scored, fact.actual
        if shared.setdefault(key[:3], observed) != observed:
            raise ValueError(f"Inconsistent counts or actual sales for {key}")
        facts[key] = fact
    return facts


def read_scores(text):
    scores = {}
    for period, model, wape, bias in csv_rows(text, SCORE_COLUMNS):
        key = period, model
        if key in scores:
            raise ValueError(f"Duplicate score {key}")
        if period != "All weeks":
            origin(period)
        if model not in MODELS:
            raise ValueError(f"Unknown model for {key}")
        values = float(wape), float(bias)
        if not all(map(math.isfinite, values)) or values[0] < 0:
            raise ValueError(f"Invalid metrics for {key}: {values}")
        scores[key] = values
    return scores


def sql_scores(facts):
    """Run the production query, including its NULL and rounding behavior."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("""
            CREATE TABLE forecast (
                week TEXT, day TEXT, outage TEXT, model TEXT, rows_scored INTEGER,
                actual REAL, forecast REAL, abs_error REAL, error REAL
            )
        """)
        db.executemany("INSERT INTO forecast VALUES (?,?,?,?,?,?,?,?,?)",
                       (key + fact for key, fact in facts.items()))
        result = db.execute((ROOT / "score.sql").read_text(encoding="utf-8"))
        if [column[0] for column in result.description] != SCORE_COLUMNS:
            raise ValueError("Unexpected score.sql columns")
        scores = {}
        for period, model, wape, bias in result:
            key = period, model
            if key in scores:
                raise ValueError(f"Duplicate SQL result {key}")
            scores[key] = wape, bias
        return scores


def compare_scores(expected, actual):
    # Both reports are already rounded to 0.001 percentage points. Even one
    # unit of disagreement at that precision changes the published result.
    if expected.keys() != actual.keys():
        raise ValueError(f"Different score keys: {expected.keys() ^ actual.keys()}")
    for key, values in expected.items():
        if actual[key] != values:
            raise ValueError(f"Score mismatch for {key}: expected {values}, got {actual[key]}")
