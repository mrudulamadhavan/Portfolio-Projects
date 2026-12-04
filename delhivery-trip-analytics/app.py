"""Delhivery trip analytics dashboard: corridors, hourly volume, OSRM vs actual."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Delhivery Trip Analytics", page_icon="🚚", layout="wide")

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@st.cache_data
def load():
    df = pd.read_csv(Path(__file__).parent / "data" / "trips.csv", parse_dates=["date"])
    df["ratio"] = df["actual_time"] / df["osrm_time"].replace(0, np.nan)
    df["day"] = df["dayofweek"].map(dict(enumerate(DAYS)))
    df["state_pair"] = df["source_state"] + " → " + df["dest_state"]
    df["city_pair"] = df["source_city"] + " → " + df["dest_city"]
    return df


df = load()

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
routes = st.sidebar.multiselect("Route type", sorted(df.route_type.unique()), default=sorted(df.route_type.unique()))
d_min, d_max = df.date.min().date(), df.date.max().date()
dates = st.sidebar.date_input("Trip creation date", (d_min, d_max), min_value=d_min, max_value=d_max)
states = st.sidebar.multiselect("Source state (optional)", sorted(df.source_state.unique()))

f = df[df.route_type.isin(routes)]
if len(dates) == 2:
    f = f[(f.date >= pd.Timestamp(dates[0])) & (f.date <= pd.Timestamp(dates[1]))]
if states:
    f = f[f.source_state.isin(states)]

st.title("🚚 Delhivery Trip Analytics")
st.caption(f"One row per trip · {d_min:%d %b} to {d_max:%d %b %Y} · times in minutes, distances in km")

if f.empty:
    st.warning("No trips match these filters.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Trips", f"{len(f):,}")
k2.metric("FTL share", f"{(f.route_type == 'FTL').mean():.0%}")
k3.metric("Median actual time", f"{f.actual_time.median():.0f} min")
k4.metric("Actual ÷ OSRM time (median)", f"{f.ratio.median():.2f}×")

tab1, tab2, tab3 = st.tabs(["🗺️ Corridors", "🕒 Hourly volume", "⏱️ OSRM vs actual"])

# ---------- Corridors ----------
with tab1:
    c1, c2 = st.columns([1, 3])
    level = c1.radio("Level", ["State", "City"], horizontal=True)
    top_n = c1.slider("Top corridors", 5, 25, 12)
    col = "state_pair" if level == "State" else "city_pair"
    src, dst = ("source_state", "dest_state") if level == "State" else ("source_city", "dest_city")
    same = (f[src] == f[dst]).mean()
    c1.metric(f"Trips staying within one {level.lower()}", f"{same:.0%}")

    corr = f.groupby(col).size().nlargest(top_n).rename("trips").reset_index()
    chart = (
        alt.Chart(corr)
        .mark_bar(color="#2563eb")
        .encode(
            x=alt.X("trips:Q", title="Trips"),
            y=alt.Y(f"{col}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=340, labelOverlap=False)),
            tooltip=[alt.Tooltip(f"{col}:N", title="Corridor"), alt.Tooltip("trips:Q", format=",")],
        )
        .properties(height=26 * top_n + 20)
    )
    c2.altair_chart(chart, width="stretch")

    if level == "State":
        top_states = f.source_state.value_counts().head(10).index
        m = f[f.source_state.isin(top_states) & f.dest_state.isin(top_states)]
        m = m.groupby(["source_state", "dest_state"]).size().rename("trips").reset_index()
        heat = (
            alt.Chart(m).mark_rect()
            .encode(
                x=alt.X("dest_state:N", title="Destination", axis=alt.Axis(labelOverlap=False, labelLimit=160, labelAngle=-45)),
                y=alt.Y("source_state:N", title="Source", axis=alt.Axis(labelOverlap=False, labelLimit=160)),
                color=alt.Color("trips:Q", scale=alt.Scale(type="sqrt", scheme="blues"), title="Trips"),
                tooltip=["source_state", "dest_state", alt.Tooltip("trips:Q", format=",")],
            )
            .properties(height=380, title="Source → destination among the 10 busiest source states")
        )
        st.altair_chart(heat, width="stretch")
    st.caption(f"{same:.0%} of the selected trips start and end in the same {level.lower()}.")

# ---------- Hourly volume ----------
with tab2:
    hourly = f.groupby(["hour", "route_type"]).size().rename("trips").reset_index()
    bars = (
        alt.Chart(hourly).mark_bar()
        .encode(
            x=alt.X("hour:O", title="Hour of day (trip creation)"),
            y=alt.Y("trips:Q", title="Trips"),
            color=alt.Color("route_type:N", title="Route", scale=alt.Scale(range=["#2563eb", "#f59e0b"])),
            tooltip=["hour", "route_type", "trips"],
        )
        .properties(height=300)
    )
    st.altair_chart(bars, width="stretch")

    hd = f.groupby(["day", "hour"]).size().rename("trips").reset_index()
    heat = (
        alt.Chart(hd).mark_rect()
        .encode(
            x=alt.X("hour:O", title="Hour"),
            y=alt.Y("day:O", sort=DAYS, title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("trips:Q", scale=alt.Scale(scheme="oranges"), title="Trips"),
            tooltip=["day", "hour", "trips"],
        )
        .properties(height=280, title="Trips by day of week and hour")
    )
    st.altair_chart(heat, width="stretch")
    peak = f.hour.value_counts().idxmax()
    st.caption(
        f"Volume is lowest around midday and highest late evening to early morning "
        f"(busiest hour in this selection: {peak}:00). Day-of-week counts depend on the 3-week window, "
        f"so treat them as indicative."
    )

# ---------- OSRM vs actual ----------
with tab3:
    longer = (f.actual_time > f.osrm_time).mean()
    a, b = st.columns(2)
    a.metric("Trips slower than OSRM predicted", f"{longer:.0%}")
    b.metric("Median extra time", f"{(f.actual_time - f.osrm_time).median():.0f} min")

    s = f.dropna(subset=["ratio"])
    s = s.sample(min(len(s), 3000), random_state=1)
    mx = float(max(s.actual_time.max(), s.osrm_time.max()))
    pts = (
        alt.Chart(s).mark_circle(size=18, opacity=0.35, color="#2563eb")
        .encode(
            x=alt.X("osrm_time:Q", title="OSRM estimated time (min)", scale=alt.Scale(type="symlog")),
            y=alt.Y("actual_time:Q", title="Actual time (min)", scale=alt.Scale(type="symlog")),
            tooltip=["trip_uuid", "route_type", "osrm_time", "actual_time"],
        )
    )
    line = alt.Chart(pd.DataFrame({"x": [0, mx], "y": [0, mx]})).mark_line(color="#dc2626", strokeDash=[5, 4]).encode(x="x", y="y")
    st.altair_chart((pts + line).properties(height=380, title="Each dot is a trip (sample of 3,000); dashed line = OSRM was exact"), width="stretch")

    c1, c2 = st.columns(2)
    hist = (
        alt.Chart(f.dropna(subset=["ratio"]).query("ratio <= 6"))
        .mark_bar(color="#f59e0b")
        .encode(x=alt.X("ratio:Q", bin=alt.Bin(step=0.25), title="Actual ÷ OSRM time (capped at 6×)"), y=alt.Y("count()", title="Trips"))
        .properties(height=260, title="How far off is OSRM?")
    )
    c1.altair_chart(hist, width="stretch")

    mc = st.slider("Min trips per corridor", 10, 100, 30)
    worst = (
        f.groupby("city_pair").agg(trips=("trip_uuid", "size"), median_ratio=("ratio", "median"))
        .query("trips >= @mc").nlargest(10, "median_ratio").reset_index()
    )
    wchart = (
        alt.Chart(worst).mark_bar(color="#dc2626")
        .encode(
            x=alt.X("median_ratio:Q", title="Median actual ÷ OSRM"),
            y=alt.Y("city_pair:N", sort="-x", title=None, axis=alt.Axis(labelLimit=340, labelOverlap=False)),
            tooltip=["city_pair", "trips", alt.Tooltip("median_ratio:Q", format=".2f")],
        )
        .properties(height=260, title="City corridors where OSRM is most optimistic")
    )
    c2.altair_chart(wchart, width="stretch")
    st.caption("OSRM models driving time only, so the gap likely includes loading, handovers and waiting at hubs "
               "(the data can't separate these). Forecasts built directly on OSRM time would run optimistic.")

with st.expander("About this data"):
    st.markdown(
        """
- Source: Delhivery trip checkpoints (144,316 rows after dropping rows with missing names), aggregated to
  26,222 trip segments and then **14,787 trips** with `prepare_data.py`.
- Cities are normalised (e.g. `Bangalore`/`Blr` → `Bengaluru`). Hour and weekday come from trip creation time.
- `actual_time` and `osrm_time` are summed across segments, in minutes. The original notebook labels a similar
  duration column "hours" but it is in minutes.
- The data spans about three weeks, so seasonal conclusions can't be drawn from it.
        """
    )
