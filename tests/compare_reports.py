"""Compare a regenerated build with a preserved reference directory."""

import math
import sys
from pathlib import Path

from reports import OUTPUT, Fact, compare_scores, read_facts, read_scores


def compare_facts(expected, actual, *, tolerance):
    if expected.keys() != actual.keys():
        raise ValueError(f"Different fact keys: {expected.keys() ^ actual.keys()}")
    for key, reference in expected.items():
        row = actual[key]
        if row.rows_scored != reference.rows_scored:
            raise ValueError(f"Observation count mismatch for {key}")
        for field in Fact._fields[1:]:
            left, right = getattr(reference, field), getattr(row, field)
            if not math.isclose(left, right, abs_tol=tolerance, rel_tol=0):
                raise ValueError(f"{field} mismatch for {key}: expected {left}, got {right}")


def compare_reports(reference):
    def read(folder, filename):
        return (folder / filename).read_text(encoding="utf-8")

    compare_scores(read_scores(read(reference, "scores.csv")),
                   read_scores(read(OUTPUT, "scores.csv")))
    # Permit tiny changes in floating-point reductions across platforms,
    # up to one millionth of a normalized sales unit per aggregate.
    compare_facts(read_facts(read(reference, "forecast.csv")),
                  read_facts(read(OUTPUT, "forecast.csv")), tolerance=1e-6)
    print("All weekly and pooled scores, observation counts and daily aggregates match.")


if __name__ == "__main__":
    compare_reports(Path(sys.argv[1]))
