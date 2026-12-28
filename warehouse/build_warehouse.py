"""Run from the repository root with python -m warehouse.build_warehouse."""
import ctypes
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

import build
from .dimensions import CATEGORIES, EXTRA, dimensions
from .facts import pair_keys, write_facts
from .validation import check_dimensions, read_facts, reconcile, require

OUTPUT = Path("output")
DESTINATION = OUTPUT / "powerbi"


def peak_working_set():
    """Process high-water mark in bytes, including native libraries."""
    if sys.platform == "win32":
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7)]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
            return counters.peak
    elif sys.platform in ("linux", "darwin"):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform == "linux" else 1)
    return None


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def table_info(path):
    metadata = pq.read_metadata(path)
    return {"rows": metadata.num_rows, "columns": metadata.num_columns, "bytes": path.stat().st_size}


def generate(folder):
    started = time.perf_counter()
    df = build.read_panel(EXTRA)
    require(df.activity_flag.isin([0, 1]).all(), "Invalid activity flag")
    require(np.isfinite(df.discount).all(), "Non-finite discount")
    discount = {"zeros": int(df.discount.eq(0).sum()), "above_one": int(df.discount.gt(1).sum()),
                "minimum": float(df.discount.min()), "maximum": float(df.discount.max())}
    pairs = pair_keys(df)
    require(len(pairs["StoreKey"]) == 50_000, "Incorrect series count")
    tables = dimensions(df)
    for name, table in tables.items():
        path = folder / (name + ".parquet")
        pq.write_table(table, path, compression="zstd")
        saved = pq.read_table(path)
        require(saved.equals(table), f"Round-trip mismatch for {name}")
        tables[name] = saved
    check_dimensions(tables, pairs)
    write_facts(folder, df, pairs)
    daily = read_facts(folder, df, pairs, tables)
    quality = {
        "status": "passed",
        "verified": ["source hashes, counts, dates and complete unique histories",
                     "dimension mappings, unique keys and fact references",
                     "daily grain, coverage, required values, finite measures and bounds",
                     "sales, discount, activity and availability against source",
                     "origin, horizon, shared actuals and row-level errors",
                     "weekly counts, daily aggregates and SQL scores"],
        "source_rows": len(df), "pairs": len(pairs["StoreKey"]), "dates": len(build.DATES),
        "cities": int(df.city_id.nunique()),
        "categories": {name: int(df[name].nunique()) for name in CATEGORIES},
        "discount_raw": discount,
        "reconciliation": reconcile(daily, OUTPUT),
    }
    write_json(folder / "quality-report.json", quality)
    manifest = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "source": "FreshRetailNet-50K, Yangyang Wang et al. (2025), CC BY 4.0",
        "dataset": "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K",
        "paper": "https://arxiv.org/abs/2505.16319",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "derived_work": "Selected and reshaped fields, historical forecasts and errors. No endorsement implied.",
        "inputs": {part: {"sha256": sha, "rows": count} for part, (sha, count) in build.SOURCES.items()},
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "pyarrow", "scikit-learn")},
        "seed": build.SEED, "sample_pairs": build.SAMPLE_SIZE, "regressor": build.PARAMETERS,
        "training_origins": [build.DATES[t] for t in build.TRAIN_ORIGINS],
        "evaluation_origins": [build.DATES[t] for t in build.EVAL_ORIGINS],
        "history_days": 28, "horizon_days": 7, "compression": "zstd",
        "tables": {p.stem: table_info(p) for p in sorted(folder.glob("*.parquet"))},
        "quality": "passed", "peak_working_set_bytes": peak_working_set(),
        "generation_and_validation_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(folder / "manifest.json", manifest)
    return manifest


def publish(folder, target):
    """Swap only completed directories. Preserve the last good copy on rename failure."""
    if not target.exists():
        folder.rename(target)
        return
    names = {p.name for p in folder.iterdir()}
    if {p.name for p in target.iterdir()} != names or not (target / "manifest.json").is_file():
        raise ValueError(f"Unexpected existing contents in {target}, refusing to replace")
    previous = target.with_name(f".powerbi-previous-{uuid4().hex}")
    target.rename(previous)
    try:
        folder.rename(target)
    except BaseException:
        previous.rename(target)
        raise
    for name in names:
        (previous / name).unlink()
    previous.rmdir()


def build_and_publish(target):
    # TemporaryDirectory uses mode 0700 on Windows. A rename can carry that
    # private ACL into the published tree. Inherit from the destination parent.
    folder = target.with_name(f".powerbi-build-{uuid4().hex}")
    folder.mkdir(exist_ok=False)  # Never clean up a directory we did not create.
    try:
        manifest = generate(folder)
        publish(folder, target)
    except BaseException as error:
        # Only the flat staging directory belongs to this attempt. Leave the
        # live directory and any previous copy needed for recovery alone.
        try:
            if folder.exists():
                for file in folder.iterdir():
                    file.unlink()
                folder.rmdir()
        except OSError as cleanup_error:
            error.add_note(f"Could not clean up {folder}: {cleanup_error}")
        raise
    return manifest


def main():
    os.environ["OMP_NUM_THREADS"] = "2"
    manifest = build_and_publish(DESTINATION)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
