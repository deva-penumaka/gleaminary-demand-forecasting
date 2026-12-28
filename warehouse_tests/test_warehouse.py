"""Small offline fixtures, separate from NumPy-only discovery in tests/."""
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

from build import DATES, availability_keys
from warehouse.build_warehouse import build_and_publish, publish
from warehouse.dimensions import date_key, dimensions
from warehouse.facts import forecast_day, pair_keys, sales_day
from warehouse.validation import check_dimensions, check_forecast, check_sales, compare


def panel():
    return pd.DataFrame({
        "dt": DATES * 2, "holiday_flag": 0,
        "product_id": np.repeat([2, 5], 97), "store_id": 10, "city_id": 4,
        "first_category_id": 1, "second_category_id": 3, "third_category_id": 9,
    })


class DimensionTests(unittest.TestCase):
    def setUp(self):
        self.df = panel()
        self.tables = dimensions(self.df)
        self.pairs = pair_keys(self.df)

    def test_keys_and_labels(self):
        check_dimensions(self.tables, self.pairs)
        self.assertEqual(self.tables["DimProduct"]["ProductKey"].to_pylist(), [3, 6])
        self.assertEqual(self.tables["DimStore"]["CityLabel"].to_pylist(), ["City 4"])
        self.assertEqual(self.tables["DimModel"]["IsBaseline"].to_pylist(), [True] * 3 + [False])
        self.assertEqual(self.tables["DimAvailability"]["AvailabilityKey"].to_pylist(), [1, 2, 3])

    def test_dates_and_week_boundaries(self):
        calendar = self.tables["DimDate"].to_pylist()
        self.assertIsNone(calendar[61]["ForecastEvaluationWeekStart"])
        self.assertEqual(sum(row["IsEvaluationPeriod"] for row in calendar), 35)
        self.assertEqual(calendar[68]["WeekStartDate"], date(2024, 6, 3))
        self.assertEqual(calendar[68]["ForecastEvaluationWeekStart"], date(2024, 5, 29))
        self.assertEqual(calendar[69]["ForecastEvaluationWeekStart"], date(2024, 6, 5))
        self.assertEqual(calendar[-1]["DateKey"], 20240702)
        self.assertEqual(date_key(date(2024, 2, 29)), 20240229)

    def test_conflicting_attributes(self):
        for field in ("city_id", "third_category_id", "second_category_id", "first_category_id", "holiday_flag"):
            df = self.df.copy()
            df.loc[0, field] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Conflicting"):
                dimensions(df)

    def test_duplicate_dimension_key(self):
        table = self.tables["DimStore"]
        self.tables["DimStore"] = pa.concat_tables([table, table])
        with self.assertRaisesRegex(ValueError, "Duplicate StoreKey"):
            check_dimensions(self.tables, self.pairs)

    def test_unknown_product(self):
        self.pairs["ProductKey"][1] = 99
        with self.assertRaisesRegex(ValueError, "Unknown ProductKey"):
            check_dimensions(self.tables, self.pairs)

    def test_duplicate_pair(self):
        self.pairs["ProductKey"][1] = 3
        with self.assertRaisesRegex(ValueError, "Duplicate pair"):
            check_dimensions(self.tables, self.pairs)


class FactTests(unittest.TestCase):
    def setUp(self):
        self.origin = date(2024, 5, 29)
        self.day = date(2024, 6, 4)
        self.pairs = pair_keys(panel())
        self.source = pd.DataFrame(dict(sale_amount=[0., 4.], stock_hour6_22_cnt=[0, 4],
                                        discount=[0., 1.088], activity_flag=[1, 0]))
        self.sales = sales_day(self.day, self.pairs, *self.source.to_numpy().T).to_pandas()
        self.source["store_id"] = [10, 10]
        self.source["product_id"] = [2, 5]
        self.frame = self.predictions(self.day)

    def predictions(self, day):
        return forecast_day(day, self.origin, self.pairs, 1, self.sales.ActualSales.to_numpy(),
                            self.sales.StockoutHours.to_numpy(), np.array([2., 2.])).to_pandas()

    def test_stockout_edges_and_raw_discount(self):
        np.testing.assert_array_equal(availability_keys(np.array([0, 1, 3, 4, 16])), [1, 2, 2, 3, 3])
        check_sales(self.sales, self.pairs, self.day, self.source)
        self.assertEqual(self.sales.DiscountRaw.tolist(), [0., 1.088])

    def test_all_horizons_across_month_end(self):
        for i in range(7):
            day = self.origin + timedelta(days=i)
            frame = self.predictions(day)
            self.assertEqual(frame.ForecastHorizonDay.tolist(), [i + 1] * 2)
            check_forecast(frame, self.pairs, day, 1, self.sales)

    def test_outside_evaluation(self):
        for day in (date(2024, 5, 28), date(2024, 7, 3)):
            frame = self.predictions(day)
            frame["ForecastHorizonDay"] = (day.weekday() - 2) % 7 + 1
            frame["ForecastOriginDateKey"] = date_key(day - timedelta(days=(day.weekday() - 2) % 7))
            with self.assertRaisesRegex(ValueError, "horizon"):
                check_forecast(frame, self.pairs, day, 1, self.sales)

    def test_duplicate_and_missing_records(self):
        for frame in (self.frame, self.sales):
            for invalid in (frame.iloc[[0, 0]], frame.iloc[:1], frame.drop(columns="ActualSales")):
                with self.assertRaises(ValueError):
                    if "ModelKey" in invalid:
                        check_forecast(invalid, self.pairs, self.day, 1, self.sales)
                    else:
                        check_sales(invalid, self.pairs, self.day, self.source)

    def test_invalid_sales(self):
        for field, value in [("StockoutHours", 17), ("DiscountRaw", np.nan),
                             ("ActualSales", -1), ("AvailabilityKey", 3), ("StoreKey", 99)]:
            frame = self.sales.copy()
            frame.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_sales(frame, self.pairs, self.day, self.source)

    def test_incorrect_forecast_fields(self):
        for field, value in [("SignedError", -2), ("AbsoluteError", 0), ("ActualSales", 1),
                             ("ForecastSales", -1), ("ForecastSales", np.inf), ("ModelKey", 2),
                             ("AvailabilityKey", 2), ("DateKey", 20240605),
                             ("ForecastOriginDateKey", 20240530), ("ForecastHorizonDay", 0)]:
            frame = self.frame.copy()
            frame.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_forecast(frame, self.pairs, self.day, 1, self.sales)


class DeliveryTests(unittest.TestCase):
    def test_publish_inherits_parent_directory_defaults_and_replaces_complete_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "powerbi"
            stages = []

            def generate_fixture(folder):
                self.assertEqual(folder.parent, target.parent)
                self.assertRegex(folder.name, r"^\.powerbi-build-[0-9a-f]{32}$")
                stages.append(folder)
                (folder / "manifest.json").write_text(str(len(stages)))
                (folder / "test.parquet").write_bytes(b"fixture")
                if len(stages) == 2:
                    self.assertEqual((target / "manifest.json").read_text(), "1")
                return {"quality": "passed"}

            with patch("warehouse.build_warehouse.generate", side_effect=generate_fixture), \
                    patch("os.mkdir", wraps=os.mkdir) as mkdir:
                for run in (1, 2):
                    self.assertEqual(build_and_publish(target), {"quality": "passed"})
                    self.assertEqual((target / "manifest.json").read_text(), str(run))
                    self.assertEqual(list(target.parent.iterdir()), [target])
            self.assertNotEqual(*stages)
            # pathlib's ordinary mkdir mode allows Windows ACL inheritance.
            self.assertEqual(mkdir.call_count, 2)
            for call, stage in zip(mkdir.call_args_list, stages, strict=True):
                self.assertEqual(call.args, (stage, 0o777))

    def test_staging_collision_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collision = root / ".powerbi-build-existing"
            collision.mkdir()
            marker = collision / "existing.txt"
            marker.write_text("keep")
            with patch("warehouse.build_warehouse.uuid4") as identifier, \
                    patch("warehouse.build_warehouse.generate") as generate:
                identifier.return_value.hex = "existing"
                with self.assertRaises(FileExistsError):
                    build_and_publish(root / "powerbi")
                generate.assert_not_called()
            self.assertEqual(marker.read_text(), "keep")

    def test_validation_failure_cleans_only_this_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "powerbi"
            backup = target.with_name(".powerbi-backup-existing")
            for folder in (target, backup):
                folder.mkdir()
                (folder / "manifest.json").write_text("keep")

            def fail_validation(folder):
                (folder / "partial.parquet").write_bytes(b"incomplete")
                raise ValueError("validation failed")

            with patch("warehouse.build_warehouse.generate", side_effect=fail_validation), \
                    self.assertRaisesRegex(ValueError, "validation failed"):
                build_and_publish(target)
            self.assertEqual(set(target.parent.iterdir()), {target, backup})
            for folder in (target, backup):
                self.assertEqual((folder / "manifest.json").read_text(), "keep")

    def test_unexpected_live_files_prevent_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "powerbi"
            target.mkdir()
            (target / "manifest.json").write_text("keep")
            (target / "extra.txt").write_text("untouched")
            with patch("warehouse.build_warehouse.generate",
                       side_effect=lambda folder: (folder / "manifest.json").write_text("new")), \
                    self.assertRaisesRegex(ValueError, "Unexpected existing contents"):
                build_and_publish(target)
            self.assertEqual((target / "manifest.json").read_text(), "keep")
            self.assertEqual((target / "extra.txt").read_text(), "untouched")
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_reconciliation_tolerance_and_exact_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.csv"
            frame = pd.DataFrame({"model": ["a"], "rows_scored": [10], "actual": [3.]})
            frame.to_csv(path, index=False)
            frame["actual"] += 1e-8
            compare(frame, path, ["model"], 1, 1e-6)
            for field in ("rows_scored", "actual"):
                changed = frame.copy()
                changed[field] += 1
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    compare(changed, path, ["model"], 1, 1e-6)

    def test_failed_swap_restores_last_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            new, old = Path(tmp) / "new", Path(tmp) / "old"
            for folder in (new, old):
                folder.mkdir()
                (folder / "manifest.json").write_text(folder.name)
            rename = Path.rename

            def fail_publication(source, target):
                if source == new:
                    raise PermissionError("locked")
                return rename(source, target)

            with patch.object(Path, "rename", fail_publication), self.assertRaises(PermissionError):
                publish(new, old)
            self.assertEqual((old / "manifest.json").read_text(), "old")
