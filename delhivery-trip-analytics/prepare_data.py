"""Raw Delhivery checkpoint rows -> trip-level table (mirrors Delhivery_Casestudy.ipynb).

Usage: python prepare_data.py [path/to/delhivery_data.csv]
Default input: data/raw/delhivery_data.csv. Output: data/trips.csv
"""
import sys
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "data/raw/delhivery_data.csv"
OUT = "data/trips.csv"


def state(x):
    return x.split("(")[1][:-1]


def city(x):
    c = x.split(" (")[0].split("_")[0]
    fixes = {
        "pnq vadgaon sheri dpc": "vadgaonsheri", "pnq pashan dpc": "pune",
        "pnq rahatani dpc": "pune", "pune balaji nagar": "pune",
        "hbr layout pc": "bengaluru", "bhopal mp nagar": "bhopal",
        "mumbai antop hill": "mumbai",
    }
    c = fixes.get(c, c)
    # Extra aliases beyond the notebook: airport / short codes and spelling variants
    aliases = {
        "bangalore": "bengaluru", "blr": "bengaluru", "maa": "chennai", "fbd": "faridabad",
        "del": "delhi", "ccu": "kolkata", "amd": "ahmedabad", "ggn": "gurgaon", "mumbai hub": "mumbai", "amdavad": "ahmedabad",
    }
    return aliases.get(c, c)


df = pd.read_csv(RAW)
for c in ["trip_creation_time", "od_start_time", "od_end_time"]:
    df[c] = pd.to_datetime(df[c])
df = df.dropna(subset=["source_name", "destination_name"]).reset_index(drop=True)

# Segment level: one row per trip + source + destination
df["TSD_ID"] = df["trip_uuid"] + df["source_center"] + df["destination_center"]
seg_cols = ["segment_actual_time", "segment_osrm_distance", "segment_osrm_time"]
for c in seg_cols:
    df[c + "_sum"] = df.groupby("TSD_ID")[c].cumsum()

seg = df.groupby("TSD_ID").agg(
    trip_creation_time=("trip_creation_time", "first"), route_type=("route_type", "first"),
    trip_uuid=("trip_uuid", "first"), source_name=("source_name", "first"),
    destination_name=("destination_name", "last"), od_start_time=("od_start_time", "first"),
    od_end_time=("od_end_time", "first"), start_scan_to_end_scan=("start_scan_to_end_scan", "first"),
    actual_distance_to_destination=("actual_distance_to_destination", "last"),
    osrm_distance=("osrm_distance", "last"), actual_time=("actual_time", "last"),
    osrm_time=("osrm_time", "last"), segment_actual_time_sum=("segment_actual_time_sum", "last"),
    segment_osrm_distance_sum=("segment_osrm_distance_sum", "last"),
    segment_osrm_time_sum=("segment_osrm_time_sum", "last"),
).reset_index()
seg = seg.sort_values(["TSD_ID", "od_end_time"])
# Note: the notebook calls this "od_timediff_in_hours" but it is in MINUTES (seconds / 60).
seg["od_duration_min"] = (seg["od_end_time"] - seg["od_start_time"]).dt.total_seconds() / 60

# Trip level: one row per trip
trip = seg.groupby("trip_uuid").agg(
    trip_creation_time=("trip_creation_time", "first"), route_type=("route_type", "first"),
    source_name=("source_name", "first"), destination_name=("destination_name", "last"),
    start_scan_to_end_scan=("start_scan_to_end_scan", "sum"), od_duration_min=("od_duration_min", "sum"),
    actual_distance_to_destination=("actual_distance_to_destination", "sum"),
    osrm_distance=("osrm_distance", "sum"), actual_time=("actual_time", "sum"),
    osrm_time=("osrm_time", "sum"),
).reset_index()

for side, col in [("source", "source_name"), ("dest", "destination_name")]:
    low = trip[col].str.lower()
    trip[f"{side}_state"] = low.map(state).str.title()
    trip[f"{side}_city"] = low.map(city).str.title()
trip["hour"] = trip["trip_creation_time"].dt.hour
trip["dayofweek"] = trip["trip_creation_time"].dt.dayofweek
trip["date"] = trip["trip_creation_time"].dt.date
trip["month"] = trip["trip_creation_time"].dt.month

keep = ["trip_uuid", "date", "month", "hour", "dayofweek", "route_type", "source_state", "source_city",
        "dest_state", "dest_city", "actual_distance_to_destination", "osrm_distance",
        "actual_time", "osrm_time", "od_duration_min"]
trip[keep].to_csv(OUT, index=False)
print(len(df), len(seg), len(trip), "->", OUT)
