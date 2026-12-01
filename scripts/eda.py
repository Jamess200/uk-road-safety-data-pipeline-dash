#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Exploratory analysis of the processed road safety tables.

Writes charts to reports/figures/ and a short summary of the headline numbers
to reports/eda_summary.md. Every number in the summary is calculated here.

Run:
    python scripts/eda.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import DAY_ORDER, FIGURES, REPORTS, load_casualties, load_collisions

# ------------------ Chart style ------------------
BLUE = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue_ramp", ["#cce3fd", "#338ced", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"Saved {FIGURES / name}")


def ksi_share(df: pd.DataFrame, by: str, min_rows: int = 500) -> pd.DataFrame:
    """Share of rows that are killed-or-seriously-injured, by group."""
    out = df.groupby(by).agg(rows=("is_ksi", "size"), ksi=("is_ksi", "sum"))
    out = out[out["rows"] >= min_rows]
    out["ksi_share"] = out["ksi"] / out["rows"]
    return out


def barh_share(table: pd.DataFrame, title: str, xlabel: str, name: str) -> None:
    """Horizontal bars of a share, sorted, each labelled with its value."""
    table = table.sort_values("ksi_share")
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(table) + 1.4))
    bars = ax.barh(table.index.astype(str), table["ksi_share"] * 100, color=BLUE, height=0.55)
    for bar, value in zip(bars, table["ksi_share"] * 100):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2, f"{value:.0f}%",
                va="center", ha="left", color=INK, fontsize=9)
    ax.set_xlim(0, table["ksi_share"].max() * 100 * 1.15)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, name)


def main() -> None:
    acc = load_collisions()
    cas = load_casualties()
    years = sorted(acc["collision_year"].unique().tolist())

    # 1. Collisions per year, one panel per severity (each with its own scale).
    per_year = acc.pivot_table(index="collision_year", columns="severity", values="collision_index", aggfunc="count")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for ax, sev in zip(axes, ["Fatal", "Serious", "Slight"]):
        series = per_year[sev]
        ax.plot(series.index, series.values, color=BLUE, linewidth=2, marker="o", markersize=6)
        ax.set_title(sev)
        ax.set_xticks(years)
        ax.set_ylim(0, series.max() * 1.2)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.annotate(f"{series.iloc[-1]:,.0f}", (series.index[-1], series.iloc[-1]),
                    textcoords="offset points", xytext=(0, 8), ha="center", color=INK, fontsize=9)
    fig.suptitle("Reported collisions per year, by severity", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "collisions_per_year_by_severity.png")

    # 2. When collisions happen: hour of day by day of week.
    grid = (acc.dropna(subset=["hour"])
               .pivot_table(index="day_name", columns="hour", values="collision_index", aggfunc="count")
               .reindex(DAY_ORDER))
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    image = ax.imshow(grid.values, aspect="auto", cmap=BLUE_RAMP)
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(range(len(DAY_ORDER)))
    ax.set_yticklabels(DAY_ORDER)
    ax.set_xlabel("Hour of day")
    ax.set_title(f"When collisions happen ({years[0]} to {years[-1]})")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Collisions")
    colorbar.outline.set_visible(False)
    save(fig, "collisions_by_hour_and_day.png")

    # 3. Share of collisions that are fatal or serious, by speed limit.
    speed = ksi_share(acc.dropna(subset=["speed_limit"]), "speed_limit")
    speed.index = [f"{int(s)} mph" for s in speed.index]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars = ax.bar(speed.index, speed["ksi_share"] * 100, color=BLUE, width=0.55)
    for bar, value in zip(bars, speed["ksi_share"] * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{value:.0f}%",
                ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_ylabel("Fatal or serious (%)")
    ax.set_xlabel("Speed limit")
    ax.set_ylim(0, speed["ksi_share"].max() * 100 * 1.18)
    ax.set_title("Share of collisions that are fatal or serious, by speed limit")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "ksi_share_by_speed_limit.png")

    # 4. Same share by light conditions.
    light = ksi_share(acc[acc["light"] != "Unknown"], "light")
    barh_share(light, "Share of collisions that are fatal or serious, by light conditions",
               "Fatal or serious (%)", "ksi_share_by_light.png")

    # 5. Share of casualties killed or seriously injured, by road-user group.
    users = ksi_share(cas, "road_user")
    barh_share(users, "Share of casualties killed or seriously injured, by road user",
               "Killed or seriously injured (%)", "ksi_share_by_road_user.png")

    # ------------------ Summary ------------------
    area = ksi_share(acc[acc["area"].isin(["Urban", "Rural"])], "area")
    busiest = grid.stack().idxmax()
    totals = acc["severity"].value_counts()

    lines = [
        "# Exploratory analysis summary",
        "",
        f"Source: DfT road safety data, {years[0]} to {years[-1]}. All figures are calculated by `scripts/eda.py`.",
        "",
        "## Headline numbers",
        "",
        f"- Collisions: {len(acc):,} (fatal {totals['Fatal']:,}, serious {totals['Serious']:,}, slight {totals['Slight']:,})",
        f"- Casualties: {len(cas):,}",
        f"- Share of collisions that are fatal or serious: {acc['is_ksi'].mean():.1%}",
        f"- Busiest hour of the week: {busiest[0]} at {int(busiest[1]):02d}:00",
        "",
        "## Collisions per year",
        "",
        "| Year | Fatal | Serious | Slight | Total |",
        "|---|---|---|---|---|",
    ]
    for year, row in per_year.iterrows():
        lines.append(f"| {year} | {row['Fatal']:,} | {row['Serious']:,} | {row['Slight']:,} | {row.sum():,} |")

    def share_table(title: str, first_column: str, table: pd.DataFrame, noun: str) -> list[str]:
        out = ["", f"## {title}", "", f"| {first_column} | {noun} | Fatal or serious | Share |", "|---|---|---|---|"]
        for name, row in table.sort_values("ksi_share", ascending=False).iterrows():
            out.append(f"| {name} | {int(row['rows']):,} | {int(row['ksi']):,} | {row['ksi_share']:.1%} |")
        return out

    lines += share_table("Fatal or serious share by speed limit", "Speed limit", speed, "Collisions")
    lines += share_table("Fatal or serious share by area", "Area", area, "Collisions")
    lines += share_table("Fatal or serious share by light conditions", "Light", light, "Collisions")
    lines += share_table("Killed or seriously injured share by road user", "Road user", users, "Casualties")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORTS / 'eda_summary.md'}")


if __name__ == "__main__":
    main()
