"""
UK Road Safety dashboard.

Reads the processed Parquet tables built by scripts/load_merge.py and lets you
filter collisions by year, severity, area and speed limit.

Run from the repository root:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import DAY_ORDER, load_casualties, load_collisions  # noqa: E402

BLUE = "#257de0"
SEVERITY_ORDER = ["Fatal", "Serious", "Slight"]
SEVERITY_COLOURS = {"Fatal": "#0e3d7e", "Serious": "#257de0", "Slight": "#84b9f3"}
MAP_POINTS = 5000

st.set_page_config(page_title="UK Road Safety", layout="wide")


@st.cache_data(show_spinner="Loading collisions...")
def collisions() -> pd.DataFrame:
    columns = ["collision_index", "collision_year", "severity", "is_ksi", "area", "speed_limit",
               "day_name", "hour", "latitude", "longitude"]
    return load_collisions()[columns]


@st.cache_data(show_spinner="Loading casualties...")
def casualties() -> pd.DataFrame:
    return load_casualties()[["collision_index", "road_user", "is_ksi"]]


def tidy(fig, height: int = 340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10),
                      legend_title_text="", plot_bgcolor="white")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e6e6e6")
    return fig


st.title("UK Road Safety")
st.caption("Reported personal-injury road collisions in Great Britain. Source: Department for Transport road safety data.")

try:
    acc = collisions()
    cas = casualties()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

# ------------------ Filters ------------------
with st.sidebar:
    st.header("Filters")
    all_years = sorted(acc["collision_year"].unique().tolist())
    years = st.multiselect("Year", all_years, default=all_years)
    severities = st.multiselect("Severity", SEVERITY_ORDER, default=SEVERITY_ORDER)
    areas = st.multiselect("Area", ["Urban", "Rural"], default=["Urban", "Rural"])
    all_speeds = sorted(int(s) for s in acc["speed_limit"].dropna().unique())
    speeds = st.multiselect("Speed limit (mph)", all_speeds, default=all_speeds)

# A filter only narrows the data when something has been deselected, so collisions
# with a missing area or speed limit still count while every option is selected.
view = acc[acc["collision_year"].isin(years) & acc["severity"].isin(severities)]
if set(areas) != {"Urban", "Rural"}:
    view = view[view["area"].isin(areas)]
if set(speeds) != set(all_speeds):
    view = view[view["speed_limit"].isin(speeds)]

if view.empty:
    st.warning("No collisions match these filters.")
    st.stop()

# ------------------ Headline numbers ------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Collisions", f"{len(view):,}")
k2.metric("Fatal", f"{(view['severity'] == 'Fatal').sum():,}")
k3.metric("Serious", f"{(view['severity'] == 'Serious').sum():,}")
k4.metric("Fatal or serious", f"{view['is_ksi'].mean():.1%}")

# ------------------ Trend and speed limit ------------------
left, right = st.columns(2)

with left:
    st.subheader("Collisions per year")
    per_year = (view.groupby(["collision_year", "severity"]).size().reset_index(name="collisions"))
    per_year["collision_year"] = per_year["collision_year"].astype(str)
    fig = px.bar(per_year, x="collision_year", y="collisions", color="severity",
                 category_orders={"severity": SEVERITY_ORDER}, color_discrete_map=SEVERITY_COLOURS,
                 labels={"collision_year": "Year", "collisions": "Collisions"})
    fig.update_traces(marker_line_color="white", marker_line_width=2)
    st.plotly_chart(tidy(fig))

with right:
    st.subheader("Fatal or serious share by speed limit")
    by_speed = view.groupby("speed_limit").agg(collisions=("is_ksi", "size"), share=("is_ksi", "mean")).reset_index()
    by_speed["speed"] = by_speed["speed_limit"].astype(int).astype(str) + " mph"
    by_speed["percent"] = by_speed["share"] * 100
    fig = px.bar(by_speed, x="speed", y="percent", text=by_speed["percent"].map("{:.0f}%".format),
                 hover_data={"collisions": ":,", "percent": ":.1f"},
                 labels={"speed": "Speed limit", "percent": "Fatal or serious (%)"})
    fig.update_traces(marker_color=BLUE, textposition="outside", cliponaxis=False)
    st.plotly_chart(tidy(fig))

# ------------------ Time of week ------------------
st.subheader("When collisions happen")
grid = (view.dropna(subset=["hour"])
            .pivot_table(index="day_name", columns="hour", values="collision_index", aggfunc="count", fill_value=0)
            .reindex(DAY_ORDER))
fig = px.imshow(grid, aspect="auto", color_continuous_scale=["#cce3fd", "#338ced", "#0e3d7e"],
                labels=dict(x="Hour of day", y="", color="Collisions"))
fig.update_xaxes(dtick=1)
st.plotly_chart(tidy(fig, height=320))

# ------------------ Road users and map ------------------
left, right = st.columns(2)

with left:
    st.subheader("Killed or seriously injured share by road user")
    people = cas[cas["collision_index"].isin(view["collision_index"])]
    by_user = people.groupby("road_user").agg(casualties=("is_ksi", "size"), share=("is_ksi", "mean")).reset_index()
    by_user = by_user[by_user["casualties"] >= 50].sort_values("share")
    by_user["percent"] = by_user["share"] * 100
    fig = px.bar(by_user, x="percent", y="road_user", orientation="h",
                 text=by_user["percent"].map("{:.0f}%".format),
                 hover_data={"casualties": ":,", "percent": ":.1f"},
                 labels={"percent": "Killed or seriously injured (%)", "road_user": ""})
    fig.update_traces(marker_color=BLUE, textposition="outside", cliponaxis=False)
    st.plotly_chart(tidy(fig, height=380))

with right:
    st.subheader("Where fatal and serious collisions happen")
    located = view[view["is_ksi"]].dropna(subset=["latitude", "longitude"])
    points = located.sample(n=min(MAP_POINTS, len(located)), random_state=42)
    if points.empty:
        st.info("No fatal or serious collisions with coordinates match these filters.")
    else:
        st.map(points[["latitude", "longitude"]], size=20, color=BLUE)
        st.caption(f"A random sample of {len(points):,} of the {len(located):,} fatal or serious collisions shown.")

with st.expander("Show the data behind the charts"):
    st.dataframe(per_year.rename(columns={"collision_year": "Year", "severity": "Severity", "collisions": "Collisions"}),
                 hide_index=True)
