"""Corrupt only small in-memory examples. No report files are written."""

import unittest

from compare_reports import compare_facts
from reports import FACT_COLUMNS, SCORE_COLUMNS, compare_scores, read_facts, read_scores

HEADER = ",".join(FACT_COLUMNS) + "\n"
ROW = "2024-05-29,2024-05-29,No recorded outage,Last week,2,20,21,5,1\n"
OTHER = ROW.replace("Last week", "Gradient boosting")
SCORES = ",".join(SCORE_COLUMNS) + "\nAll weeks,Last week,25,5\n"


class InvalidReportTests(unittest.TestCase):
    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "columns"):
            read_facts(HEADER.replace("day,", "") + ROW)

    def test_missing_value(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            read_facts(HEADER + ROW.replace(",20,", ",,"))

    def test_duplicate_fact_and_score_keys(self):
        with self.assertRaisesRegex(ValueError, "Duplicate fact"):
            read_facts(HEADER + ROW + ROW)
        with self.assertRaisesRegex(ValueError, "Duplicate score"):
            read_scores(SCORES + "All weeks,Last week,12,3\n")

    def test_invalid_dates_models_and_outages(self):
        for old, new in [("2024-05-29", "2024-02-30"), (",2024-05-29", ",2024-06-05"),
                         ("Last week", "Unknown"), ("No recorded outage", "All")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                read_facts(HEADER + ROW.replace(old, new))

    def test_invalid_quantities_and_counts(self):
        for old, new in [(",20,", ",NaN,"), (",21,", ",inf,"), (",21,", ",-1,"),
                         (",2,", ",2.5,"), (",2,", ",-1,"), (",5,", ",bad,")]:
            with self.subTest(new=new), self.assertRaises(ValueError):
                read_facts(HEADER + ROW.replace(old, new))
        with self.assertRaisesRegex(ValueError, "Invalid metrics"):
            read_scores(SCORES.replace("25", "-inf"))

    def test_incorrect_signed_or_absolute_error(self):
        with self.assertRaisesRegex(ValueError, "signed error"):
            read_facts(HEADER + ROW.replace(",5,1", ",5,-1"))
        with self.assertRaisesRegex(ValueError, "absolute error"):
            read_facts(HEADER + ROW.replace(",5,1", ",0,1"))

    def test_inconsistent_actuals_even_with_correct_error(self):
        with self.assertRaisesRegex(ValueError, "actual sales"):
            read_facts(HEADER + ROW + OTHER.replace("20,21", "21,22"))

    def test_inconsistent_model_counts(self):
        with self.assertRaisesRegex(ValueError, "counts"):
            read_facts(HEADER + ROW + OTHER.replace(",2,", ",3,"))

    def test_changed_metrics_or_missing_period(self):
        expected = read_scores(SCORES)
        with self.assertRaisesRegex(ValueError, "Score mismatch"):
            compare_scores(expected, read_scores(SCORES.replace("25", "25.001")))
        with self.assertRaisesRegex(ValueError, "score keys"):
            compare_scores(expected, {})

    def test_stale_daily_aggregate(self):
        expected = read_facts(HEADER + ROW)
        stale = read_facts(HEADER + ROW.replace(",5,1", ",6,1"))
        with self.assertRaisesRegex(ValueError, "abs_error mismatch"):
            compare_facts(expected, stale, tolerance=1e-6)
