"""Compare the offline dashboard payload with both reports without running JS."""

import json
import re
import unittest

from compare_reports import compare_facts
from reports import MODELS, OUTPUT, Fact, compare_scores, read_facts, read_scores, sql_scores


def dashboard_payload(html):
    marker = re.search(r"\b(?:const|let|var)\s+D\s*=\s*", html)
    if marker is None:
        raise ValueError("Missing dashboard data assignment")
    payload, _ = json.JSONDecoder().raw_decode(html, marker.end())
    return payload


def dashboard_facts(rows):
    facts = {}
    for week, day, outage, model, count, *values in rows:
        key = week, day, outage, model
        if key in facts:
            raise ValueError(f"Duplicate dashboard row {key}")
        if type(count) is not int or any(type(v) not in (int, float) for v in values):
            raise ValueError(f"Expected numeric dashboard values for {key}")
        facts[key] = Fact(count, *values)
    return facts


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = (OUTPUT / "Gleaminary-Forecast.html").read_text(encoding="utf-8")
        cls.payload = dashboard_payload(html)
        cls.facts = dashboard_facts(cls.payload["rows"])

    def test_model_order_and_case_forecasts(self):
        # Case forecasts are positional and the default selection is index 3.
        self.assertEqual(self.payload["names"], list(MODELS))
        self.assertEqual(len(self.payload["cases"]), 2)
        for case in self.payload["cases"]:
            self.assertEqual(len(case["forecast"]), len(MODELS))
            self.assertEqual(len(case["history"]), 5)
            self.assertEqual(len(case["hours"]), 5)

    def test_all_periods_and_daily_values_match_forecast_csv(self):
        facts = read_facts((OUTPUT / "forecast.csv").read_text(encoding="utf-8"))
        # Pandas rounds HTML and formats CSV independently to eight places.
        compare_facts(facts, self.facts, tolerance=1.01e-8)

    def test_embedded_facts_reproduce_all_scores(self):
        scores = read_scores((OUTPUT / "scores.csv").read_text(encoding="utf-8"))
        compare_scores(scores, sql_scores(self.facts))
