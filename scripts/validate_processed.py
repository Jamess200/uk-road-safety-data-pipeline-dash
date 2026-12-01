#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Validate the processed Parquet tables before any analysis uses them.

Each check is a rule the tables must satisfy (keys, relationships, allowed values).
Writes reports/validation_report.md and exits with code 1 if any check fails.

Run:
    python scripts/validate_processed.py
"""

from __future__ import annotations

import sys

import pandas as pd

from common import REPORTS, load_vehicles, require_processed, COLLISIONS_PARQUET, CASUALTIES_PARQUET

UK_LAT_BOUNDS = (49.8, 60.9)
UK_LON_BOUNDS = (-8.7, 1.8)
ALLOWED_SPEEDS = {5, 10, 15, 20, 30, 40, 50, 60, 70, 80}
SEVERITIES = {1, 2, 3}

results: list[dict] = []


def check(name: str, failures: int, detail: str = "") -> None:
    """Record one check. `failures` is the number of rows (or items) breaking the rule."""
    results.append({"check": name, "passed": failures == 0, "failures": int(failures), "detail": detail})


def main() -> int:
    require_processed()
    acc = pd.read_parquet(COLLISIONS_PARQUET)
    veh = load_vehicles()
    cas = pd.read_parquet(CASUALTIES_PARQUET)

    # ---- Keys ----
    check("Collisions: collision_index is unique and never missing",
          acc["collision_index"].duplicated().sum() + acc["collision_index"].isna().sum())
    check("Vehicles: (collision_index, vehicle_reference) is unique",
          veh.duplicated(["collision_index", "vehicle_reference"]).sum())
    check("Casualties: (collision_index, vehicle_reference, casualty_reference) is unique",
          cas.duplicated(["collision_index", "vehicle_reference", "casualty_reference"]).sum())

    # ---- Relationships ----
    known = set(acc["collision_index"])
    check("Every vehicle belongs to a known collision", (~veh["collision_index"].isin(known)).sum())
    check("Every casualty belongs to a known collision", (~cas["collision_index"].isin(known)).sum())

    by_collision = acc.set_index("collision_index")
    veh_counts = veh.groupby("collision_index").size().reindex(by_collision.index, fill_value=0)
    cas_counts = cas.groupby("collision_index").size().reindex(by_collision.index, fill_value=0)
    check("number_of_vehicles matches the vehicle rows for each collision",
          (by_collision["number_of_vehicles"] != veh_counts).sum())
    check("number_of_casualties matches the casualty rows for each collision",
          (by_collision["number_of_casualties"] != cas_counts).sum())

    worst_casualty = cas.groupby("collision_index")["casualty_severity"].min().reindex(by_collision.index)
    check("Collision severity equals its most severe casualty",
          (by_collision["collision_severity"] != worst_casualty).sum())

    # ---- Allowed values ----
    check("Collision severity is 1, 2 or 3", (~acc["collision_severity"].isin(SEVERITIES)).sum())
    check("Casualty severity is 1, 2 or 3", (~cas["casualty_severity"].isin(SEVERITIES)).sum())

    speed = acc["speed_limit"].dropna()
    check("Speed limit is a legal UK limit or missing", (~speed.isin(ALLOWED_SPEEDS)).sum())

    coords = acc.dropna(subset=["latitude", "longitude"])
    outside = (~coords["latitude"].between(*UK_LAT_BOUNDS)) | (~coords["longitude"].between(*UK_LON_BOUNDS))
    check("Coordinates fall inside the UK bounding box or are missing", outside.sum(),
          f"{acc['latitude'].isna().sum():,} collisions have no coordinates")

    check("Police force is never missing", acc["police_force"].isna().sum())

    # ---- Dates ----
    dates = pd.to_datetime(acc["date"], format="%d/%m/%Y", errors="coerce")
    check("Every collision has a valid date", dates.isna().sum())
    check("The year in the date matches collision_year", (dates.dt.year != acc["collision_year"]).sum())

    years = sorted(acc["collision_year"].dropna().unique().tolist())
    gaps = sum(1 for a, b in zip(years, years[1:]) if b - a != 1)
    check("Years are consecutive with no gaps", gaps, f"years present: {', '.join(str(y) for y in years)}")

    # ---- Missing-value code fully converted ----
    for name, df in (("Collisions", acc), ("Vehicles", veh), ("Casualties", cas)):
        ints = [c for c in df.columns if pd.api.types.is_integer_dtype(df[c])]
        leftover = int(sum((df[c] == -1).sum() for c in ints))
        check(f"{name}: no -1 missing-value codes left in integer columns", leftover)

    # ---- Report ----
    REPORTS.mkdir(parents=True, exist_ok=True)
    failed = [r for r in results if not r["passed"]]
    lines = [
        "# Processed data validation report",
        "",
        f"- Collisions: {len(acc):,} rows",
        f"- Vehicles: {len(veh):,} rows",
        f"- Casualties: {len(cas):,} rows",
        f"- Checks passed: {len(results) - len(failed)} of {len(results)}",
        "",
        "| Check | Result | Rows failing | Note |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['check']} | {'Pass' if r['passed'] else 'FAIL'} | {r['failures']:,} | {r['detail']} |")
    report = REPORTS / "validation_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for r in results:
        print(f"{'PASS' if r['passed'] else 'FAIL'} | {r['check']} | {r['failures']:,}")
    print(f"\nWrote {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
