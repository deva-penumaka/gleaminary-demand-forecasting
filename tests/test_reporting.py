"""Reporting contracts and versioned FreshRetailNet-50K regression checks."""

import unittest
from collections import Counter
from datetime import date, timedelta
from itertools import product
from math import fsum

from reports import MODELS, OUTAGES, OUTPUT, compare_scores, read_facts, read_scores, sql_scores


def load_facts():
    return read_facts((OUTPUT / "forecast.csv").read_text(encoding="utf-8"))


def load_scores():
    return read_scores((OUTPUT / "scores.csv").read_text(encoding="utf-8"))


class DataQualityTests(unittest.TestCase):
    def test_fact_schema_values_grain_and_shared_actuals(self):
        facts = load_facts()
        groups = Counter(key[:3] for key in facts)
        for group, count in groups.items():
            self.assertEqual(count, len(MODELS), group)

    def test_score_schema_values_and_grain(self):
        scores = load_scores()
        periods = Counter(period for period, model in scores)
        for period, count in periods.items():
            self.assertEqual(count, len(MODELS), period)


# Update deliberately when the data, evaluation calendar or model changes.
ORIGINS = [date(2024, 5, 29) + timedelta(weeks=i) for i in range(5)]
BENCHMARKS = {
    "Gradient boosting": (35.548, -1.045),
    "4-week average": (39.007, -4.776),
    "In-stock average": (40.740, -3.015),
    "Last week": (42.193, -2.504),
}


class BacktestRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts = load_facts()
        cls.scores = load_scores()
        cls.sql = sql_scores(cls.facts)

    def test_all_days_outage_groups_and_models(self):
        expected = {
            (week.isoformat(), (week + timedelta(days=j)).isoformat(), group, model)
            for week, j, group, model in product(ORIGINS, range(7), OUTAGES, MODELS)
        }
        self.assertSetEqual(set(self.facts), expected)

    def test_observation_counts_per_model(self):
        daily, weekly, overall = Counter(), Counter(), Counter()
        for (week, day, group, model), fact in self.facts.items():
            daily[day, model] += fact.rows_scored
            weekly[week, model] += fact.rows_scored
            overall[model] += fact.rows_scored
        for totals, expected in [(daily, 50_000), (weekly, 350_000), (overall, 1_750_000)]:
            for key, count in totals.items():
                self.assertEqual(count, expected, key)

    def test_weekly_and_pooled_sql_results_match_csv(self):
        periods = ["All weeks", *(week.isoformat() for week in ORIGINS)]
        self.assertSetEqual(set(self.sql), set(product(periods, MODELS)))
        compare_scores(self.sql, self.scores)

    def test_percentages_match_independent_unrounded_sums(self):
        for (period, model), (wape, bias) in self.scores.items():
            with self.subTest(period=period, model=model):
                rows = [f for (week, _, _, name), f in self.facts.items()
                        if name == model and period in (week, "All weeks")]
                actual = fsum(f.actual for f in rows)
                # Half the last published digit, plus floating-point slack.
                tolerance = 0.0005 + 1e-9
                self.assertAlmostEqual(wape, 100 * fsum(f.abs_error for f in rows) / actual,
                                       delta=tolerance)
                net = fsum(f.forecast - f.actual for f in rows)
                self.assertAlmostEqual(bias, 100 * net / actual, delta=tolerance)

    def test_versioned_overall_benchmarks(self):
        for model, expected in BENCHMARKS.items():
            self.assertEqual(self.sql["All weeks", model], expected, model)

    def test_published_relative_wape_reduction(self):
        # Sales denominators are identical, so they cancel before rounding.
        def total_error(model):
            return fsum(f.abs_error for key, f in self.facts.items() if key[3] == model)

        baseline = total_error("4-week average")
        reduction = 100 * (baseline - total_error("Gradient boosting")) / baseline
        self.assertAlmostEqual(reduction, 8.87, delta=0.005)
