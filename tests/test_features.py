"""Exercise the production feature function without running build.py's top level."""

import ast
import unittest

import numpy as np

from reports import ROOT


def load_inputs(sales, hours):
    # build.py starts downloading and fitting on import. Compile only the
    # inputs definition and supply its two global arrays from the fixture.
    path = ROOT / "build.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    definition = next(node for node in definitions if node.name == "inputs")
    module = ast.Module(body=[definition], type_ignores=[])
    namespace = {"np": np, "sales": sales, "hours": hours}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["inputs"]


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.sales = np.arange(97, dtype=float).reshape(1, 97)
        self.hours = np.zeros_like(self.sales, dtype=int)
        self.inputs = load_inputs(self.sales, self.hours)
        self.origin = 62  # First evaluation Wednesday.

    def snapshot(self):
        features, scales, baselines = self.inputs(self.origin, slice(None))
        # Some baselines are views of the source array.
        return [a.copy() for a in (features, scales, *baselines)]

    def assert_inputs_unchanged(self, before):
        for previous, current in zip(before, self.snapshot(), strict=True):
            np.testing.assert_array_equal(current, previous)

    def test_future_sales_cannot_change_inputs_for_any_horizon(self):
        before = self.snapshot()
        self.sales[:, self.origin:] = 10000
        self.assert_inputs_unchanged(before)

    def test_future_stockouts_cannot_change_inputs(self):
        before = self.snapshot()
        self.hours[:, self.origin:] = 16
        self.assert_inputs_unchanged(before)

    def test_history_before_trailing_window_is_excluded(self):
        before = self.snapshot()
        self.hours[:, :34] = 16
        self.sales[:, :34] = 10000
        self.assert_inputs_unchanged(before)

    def test_training_sample_respects_series_order_and_target_boundary(self):
        # The training path selects a sample by index, unlike evaluation.
        sales = np.repeat([[2.0], [5.0], [8.0]], 97, axis=1)
        hours = np.zeros_like(sales, dtype=int)
        sales[:, 34:] = 1000
        hours[:, 34:] = 16
        inputs = load_inputs(sales, hours)
        features, scales, baselines = inputs(34, np.array([2, 0]))
        self.assertEqual(features.shape, (14, 10))
        np.testing.assert_allclose(scales[:, 0], [8.1, 2.1])
        np.testing.assert_array_equal(features[:, 6:9], 0)
        for baseline in baselines:
            np.testing.assert_array_equal(baseline[0], 8)
            np.testing.assert_array_equal(baseline[1], 2)

    def test_weekday_alignment_and_scale_at_origin(self):
        features, scale, last, average, available = self.snapshot()
        self.assertEqual(features.shape, (7, 10))
        np.testing.assert_array_equal(features[:, 9], np.arange(7))
        np.testing.assert_array_equal(last[0], [55, 56, 57, 58, 59, 60, 61])
        # Wednesday history is 34, 41, 48, 55. The final Tuesday is 61.
        np.testing.assert_array_equal(average[0], [44.5, 45.5, 46.5, 47.5, 48.5, 49.5, 50.5])
        np.testing.assert_array_equal(available, average)
        np.testing.assert_allclose(scale, 47.6)
        np.testing.assert_allclose(features[:, 0], last[0] / 47.6)

    def test_in_stock_filter_and_no_eligible_weekday_fallback(self):
        self.hours[0, [34, 41, 48]] = 1
        self.hours[0, [35, 42, 49, 56]] = 4
        features, _, _, _, available = self.snapshot()
        self.assertEqual(available[0, 0], 55)
        self.assertEqual(available[0, 1], 45.5)
        np.testing.assert_allclose(features[:2, 6:8], [[0.75, 0], [4, 4]])

    def test_completed_week_becomes_history_at_next_origin(self):
        self.sales[:, 62:69] = 99
        self.hours[:, 62:69] = 3
        self.origin = 69
        features, _, last, _, _ = self.snapshot()
        np.testing.assert_array_equal(last, 99)
        np.testing.assert_array_equal(features[:, 7], 3)

    def test_zero_sales_history_has_finite_features(self):
        self.sales.fill(0)
        features, scale, *_ = self.snapshot()
        np.testing.assert_allclose(scale, 0.1)
        self.assertTrue(np.isfinite(features).all())
