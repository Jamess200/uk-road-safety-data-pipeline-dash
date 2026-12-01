#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Shared helpers for the analysis scripts and the dashboard:
paths, STATS19 code labels, and a loader that adds readable columns.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# ------------------ Paths ------------------
ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

COLLISIONS_PARQUET = PROCESSED / "collisions_clean.parquet"
VEHICLES_PARQUET = PROCESSED / "vehicles_enriched.parquet"
CASUALTIES_PARQUET = PROCESSED / "casualties_enriched.parquet"

# ------------------ STATS19 code labels ------------------
SEVERITY = {1: "Fatal", 2: "Serious", 3: "Slight"}

DAY_OF_WEEK = {
    1: "Sunday", 2: "Monday", 3: "Tuesday", 4: "Wednesday",
    5: "Thursday", 6: "Friday", 7: "Saturday",
}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

URBAN_RURAL = {1: "Urban", 2: "Rural", 3: "Unallocated"}

LIGHT = {
    1: "Daylight",
    4: "Darkness - lights lit",
    5: "Darkness - lights unlit",
    6: "Darkness - no lighting",
    7: "Darkness - lighting unknown",
}

ROAD_TYPE = {
    1: "Roundabout",
    2: "One way street",
    3: "Dual carriageway",
    6: "Single carriageway",
    7: "Slip road",
    9: "Unknown",
}

WEATHER = {
    1: "Fine",
    2: "Raining",
    3: "Snowing",
    4: "Fine + high winds",
    5: "Raining + high winds",
    6: "Snowing + high winds",
    7: "Fog or mist",
    8: "Other",
    9: "Unknown",
}

# Casualty type codes grouped into road-user groups.
ROAD_USER_GROUP = {
    0: "Pedestrian",
    1: "Pedal cyclist",
    2: "Motorcyclist", 3: "Motorcyclist", 4: "Motorcyclist", 5: "Motorcyclist",
    23: "Motorcyclist", 97: "Motorcyclist",
    8: "Car occupant", 9: "Car occupant",
    10: "Bus or minibus occupant", 11: "Bus or minibus occupant",
    19: "Van or goods vehicle occupant", 20: "Van or goods vehicle occupant",
    21: "Van or goods vehicle occupant", 98: "Van or goods vehicle occupant",
}
OTHER_ROAD_USER = "Other or unknown"


def require_processed() -> None:
    """Stop with a clear message if the pipeline has not been run yet."""
    missing = [p.name for p in (COLLISIONS_PARQUET, VEHICLES_PARQUET, CASUALTIES_PARQUET) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed tables in {PROCESSED}: {', '.join(missing)}. "
            "Run `python scripts/load_merge.py` first."
        )


def label(series: pd.Series, mapping: dict[int, str], unknown: str = "Unknown") -> pd.Series:
    """Map integer codes to labels; anything not in the mapping (including NA) becomes `unknown`."""
    return series.map(mapping).fillna(unknown)


def load_collisions() -> pd.DataFrame:
    """Collisions with parsed date/time and readable label columns added."""
    require_processed()
    df = pd.read_parquet(COLLISIONS_PARQUET)

    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df["hour"] = pd.to_datetime(df["time"].astype(str), format="%H:%M:%S", errors="coerce").dt.hour
    df["month"] = df["date"].dt.month

    df["severity"] = label(df["collision_severity"], SEVERITY)
    # KSI = killed or seriously injured: the standard road-safety headline measure.
    df["is_ksi"] = df["collision_severity"].isin([1, 2])
    df["day_name"] = label(df["day_of_week"], DAY_OF_WEEK)
    df["area"] = label(df["urban_or_rural_area"], URBAN_RURAL)
    df["light"] = label(df["light_conditions"], LIGHT)
    df["road"] = label(df["road_type"], ROAD_TYPE)
    df["weather"] = label(df["weather_conditions"], WEATHER)
    return df


def load_casualties() -> pd.DataFrame:
    """Casualties with a road-user group and severity label added."""
    require_processed()
    df = pd.read_parquet(CASUALTIES_PARQUET)
    df["road_user"] = label(df["casualty_type"], ROAD_USER_GROUP, OTHER_ROAD_USER)
    df["severity"] = label(df["casualty_severity"], SEVERITY)
    df["is_ksi"] = df["casualty_severity"].isin([1, 2])
    return df


def load_vehicles() -> pd.DataFrame:
    require_processed()
    return pd.read_parquet(VEHICLES_PARQUET)
