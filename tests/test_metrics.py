"""Small hand-calculated examples passed through the real score.sql."""

import unittest

from reports import Fact, sql_scores

WEEK = "2024-05-29"
MODEL = "Last week"


def key(day=WEEK, model=MODEL):
    return WEEK, day, "No recorded outage", model


class MetricTests(unittest.TestCase):
    def test_positive_bias_means_overforecast(self):
        scores = sql_scores({key(): Fact(1, 20, 25, 5, 5)})
        self.assertEqual(scores[WEEK, MODEL], (25, 25))

    def test_negative_bias_means_underforecast(self):
        scores = sql_scores({key(): Fact(1, 20, 15, 5, -5)})
        self.assertEqual(scores[WEEK, MODEL], (25, -25))

    def test_wape_weights_by_sales_instead_of_averaging_percentages(self):
        # Daily errors of 100% and 0% average to 50%, but only 1 of 100 units was missed.
        scores = sql_scores({
            key(): Fact(1, 1, 2, 1, 1),
            key("2024-05-30"): Fact(1, 99, 99, 0, 0),
        })
        self.assertEqual(scores["All weeks", MODEL], (1, 1))

    def test_offsetting_item_errors_survive_aggregation(self):
        # Two sales of 10, forecasts of 7 and 13. The total is exact but
        # |−3| + |3| = 6, giving 30% WAPE despite zero bias.
        scores = sql_scores({key(): Fact(2, 20, 20, 6, 0)})
        self.assertEqual(scores[WEEK, MODEL], (30, 0))

    def test_models_share_one_actual_and_relative_reduction(self):
        other = "Gradient boosting"
        facts = {
            key(): Fact(1, 100, 80, 20, -20),
            key(model=other): Fact(1, 100, 110, 10, 10),
        }
        # Summing actuals across models would double sales and halve each WAPE.
        scores = sql_scores(facts)
        baseline, candidate = scores[WEEK, MODEL][0], scores[WEEK, other][0]
        self.assertEqual((baseline, candidate), (20, 10))
        self.assertEqual(100 * (baseline - candidate) / baseline, 50)

    def test_zero_sales_return_null_and_errors_still_contribute_to_pool(self):
        scores = sql_scores({
            key(): Fact(1, 0, 4, 4, 4),
            ("2024-06-05", "2024-06-05", "No recorded outage", MODEL): Fact(1, 20, 20, 0, 0),
        })
        self.assertEqual(scores[WEEK, MODEL], (None, None))
        self.assertEqual(scores["All weeks", MODEL], (20, 20))

    def test_percentages_round_to_three_decimal_places(self):
        scores = sql_scores({key(): Fact(1, 6, 5, 1, -1)})
        self.assertEqual(scores[WEEK, MODEL], (16.667, -16.667))
