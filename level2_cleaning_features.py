import os
import numpy as np
import pandas as pd

os.makedirs("outputs", exist_ok=True)

def to_minutes(val):
    parts = str(val).strip().split(":")
    if len(parts) != 3:
        return np.nan
    try:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
        if 0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59:
            return h * 60.0 + m + s / 60.0
        return np.nan
    except ValueError:
        return np.nan

def build_train_row(group):
    g = group.sort_values("SN", kind="mergesort")
    n_stops = len(g)
    if n_stops < 2:
        return None

    arr = g["arr_min"].to_numpy()
    dep = g["dep_min"].to_numpy()
    dists = g["Distance"].to_numpy()

    start_time = dep[0] if not np.isnan(dep[0]) else arr[0]
    if np.isnan(start_time):
        return None

    day_offset = 0.0
    prev_t = start_time
    halt_min = 0.0
    elapsed = 0.0

    for i in range(1, n_stops):
        a = arr[i] if not np.isnan(arr[i]) else dep[i]
        if np.isnan(a):
            return None
        if a < prev_t - 1.0:
            day_offset += 1440.0
        abs_arr = day_offset + a
        elapsed = abs_arr - start_time
        prev_t = a

        if i < n_stops - 1 and not np.isnan(dep[i]):
            d = dep[i]
            if d < prev_t - 1.0:
                day_offset += 1440.0
            abs_dep = day_offset + d
            halt = abs_dep - abs_arr
            if 0 <= halt <= 360:
                halt_min += halt
            prev_t = d

    total_dist = float(np.nanmax(dists) - np.nanmin(dists))
    return pd.Series({
        "Train_No": g["Train_No"].iloc[0],
        "Start_Station_Code": g["Station_Code"].iloc[0],
        "Start_Station_Name": g["Station_Name"].iloc[0],
        "End_Station_Code": g["Station_Code"].iloc[-1],
        "End_Station_Name": g["Station_Name"].iloc[-1],
        "origin_departure_time": g["Departure_Time"].iloc[0],
        "final_arrival_time": g["Arrival_time"].iloc[-1],
        "dep_hour": round(start_time / 60.0, 4),
        "total_distance_km": total_dist,
        "num_stops": n_stops,
        "intermediate_stops": n_stops - 2,
        "avg_stop_gap_km": round(total_dist / max(n_stops - 1, 1), 3),
        "total_halt_min": round(halt_min, 2),
        "fare_1A": float(g["1A"].iloc[-1]),
        "fare_2A": float(g["2A"].iloc[-1]),
        "fare_3A": float(g["3A"].iloc[-1]),
        "fare_SL": float(g["SL"].iloc[-1]),
        "days_crossed": int(day_offset // 1440),
        "is_overnight": int(day_offset >= 1440),
        "journey_duration_min": round(elapsed, 2),
        "journey_duration_hrs": round(elapsed / 60.0, 2),
    })

csv_path = os.path.join("data", "Dataset1.csv") if os.path.exists(os.path.join("data", "Dataset1.csv")) else "Dataset1.csv"
df = pd.read_csv(csv_path, keep_default_na=False, low_memory=False)
df.columns = [c.strip() for c in df.columns]
raw_rows = len(df)

for col in ["Train_No", "Station_Code", "Station_Name", "Arrival_time", "Departure_Time"]:
    df[col] = df[col].astype(str).str.strip()

for col in ["SN", "Route_Number", "Distance", "1A", "2A", "3A", "SL"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.drop_duplicates()
df = df.dropna(subset=["Train_No", "SN", "Distance"])
df = df.sort_values(["Train_No", "SN"], kind="mergesort")
df = df.drop_duplicates(subset=["Train_No", "SN"], keep="first")

df["arr_min"] = df["Arrival_time"].apply(to_minutes)
df["dep_min"] = df["Departure_Time"].apply(to_minutes)
df["arr_hour"] = (df["arr_min"] / 60.0).round(4)
df["dep_hour"] = (df["dep_min"] / 60.0).round(4)
df.to_csv("outputs/level2_cleaned_stops.csv", index=False)

rows = []
for _, grp in df.groupby("Train_No", sort=False):
    rec = build_train_row(grp)
    if rec is not None:
        rows.append(rec)

trains_df = pd.DataFrame(rows)
trains_df["avg_speed_kmph"] = (trains_df["total_distance_km"] / (trains_df["journey_duration_min"] / 60.0).replace(0, np.nan)).round(2)

before_filter = len(trains_df)
valid_mask = (
    (trains_df["total_distance_km"] > 0)
    & (trains_df["journey_duration_min"] > 0)
    & (trains_df["avg_speed_kmph"].between(10, 160))
    & (trains_df["journey_duration_hrs"] <= 90)
)
removed_df = trains_df[~valid_mask].copy()
removed_df.to_csv("outputs/level2_removed_outliers.csv", index=False)

trains_df = trains_df[valid_mask].copy()
trains_df["dep_hour_sin"] = np.sin(2 * np.pi * trains_df["dep_hour"] / 24.0).round(6)
trains_df["dep_hour_cos"] = np.cos(2 * np.pi * trains_df["dep_hour"] / 24.0).round(6)
trains_df.to_csv("outputs/level2_cleaned_trains_ml.csv", index=False)

print(f"Raw stop rows: {raw_rows}")
print(f"Cleaned stop rows: {len(df)}")
print(f"Trains built: {before_filter}")
print(f"Outliers removed: {len(removed_df)}")
print(f"Final ML trains: {len(trains_df)}")
print(f"Overnight trains (days_crossed >= 1): {int(trains_df['is_overnight'].sum())}")
print("\nDuration (hrs):")
print(trains_df["journey_duration_hrs"].describe().round(2).to_string())
print("\nAvg speed (km/h):")
print(trains_df["avg_speed_kmph"].describe().round(2).to_string())
print("\nDistance (km):")
print(trains_df["total_distance_km"].describe().round(2).to_string())
print("\nStops:")
print(trains_df["num_stops"].describe().round(2).to_string())
print("\nDays crossed counts:")
print(trains_df["days_crossed"].value_counts().sort_index().to_string())
