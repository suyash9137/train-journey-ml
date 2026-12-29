import os
import pandas as pd

os.makedirs("outputs", exist_ok=True)

csv_path = os.path.join("data", "Dataset1.csv") if os.path.exists(os.path.join("data", "Dataset1.csv")) else "Dataset1.csv"
raw_df = pd.read_csv(csv_path, keep_default_na=False, low_memory=False)
raw_df.columns = [c.strip() for c in raw_df.columns]

df = raw_df.copy()
for col in ["SN", "Route_Number", "Distance", "1A", "2A", "3A", "SL"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

for col in ["Train_No", "Station_Code", "Station_Name", "Arrival_time", "Departure_Time"]:
    df[col] = df[col].astype(str).str.strip()

print("Rows:", len(df))
print("Columns:", df.shape[1])
print("Unique trains:", df["Train_No"].nunique())
print("Unique stations:", df["Station_Code"].nunique())
print("\nData types:")
print(df.dtypes.to_string())

df_sorted = df.sort_values(["Train_No", "SN"], kind="mergesort")
train_summary = (
    df_sorted.groupby("Train_No", as_index=False)
    .agg(
        Route_Number=("Route_Number", "first"),
        Start_Station_Code=("Station_Code", "first"),
        Start_Station_Name=("Station_Name", "first"),
        End_Station_Code=("Station_Code", "last"),
        End_Station_Name=("Station_Name", "last"),
        Num_Stops=("SN", "count"),
        Total_Distance_km=("Distance", "max"),
        Origin_Departure=("Departure_Time", "first"),
        Final_Arrival=("Arrival_time", "last"),
    )
)
train_summary.to_csv("outputs/level1_train_summary.csv", index=False)

stats_df = pd.DataFrame({
    "Stop_Distance_km": df["Distance"].describe(),
    "Train_Total_Distance_km": train_summary["Total_Distance_km"].describe(),
    "Train_Num_Stops": train_summary["Num_Stops"].describe(),
}).round(2)
stats_df.to_csv("outputs/level1_basic_stats.csv")
print("\nBasic statistics:")
print(stats_df.to_string())

default_na_df = pd.read_csv(csv_path, low_memory=False)
default_na_nulls = int(default_na_df.isna().sum().sum())
blank_counts = int(raw_df.apply(lambda s: (s.astype(str).str.strip() == "").sum()).sum())
exact_dupes = int(raw_df.duplicated().sum())
train_sn_dupes = int(df.duplicated(subset=["Train_No", "SN"]).sum())

neg_distance = int((df["Distance"] < 0).sum())
dist_diff = df_sorted.groupby("Train_No")["Distance"].diff()
decreasing_dist = int((dist_diff < 0).sum())
same_dist = int((dist_diff == 0).sum())
zero_dist_non_origin = int(((df["SN"] > 1) & (df["Distance"] == 0)).sum())

time_rx = r"^\d{2}:\d{2}:\d{2}$"
bad_arr = int((~raw_df["Arrival_time"].astype(str).str.strip().str.match(time_rx)).sum())
bad_dep = int((~raw_df["Departure_Time"].astype(str).str.strip().str.match(time_rx)).sum())

max_sn = df.groupby("Train_No")["SN"].transform("max")
origin_arr_zero = int(((df["SN"] == 1) & (df["Arrival_time"] == "00:00:00")).sum())
dest_dep_zero = int(((df["SN"] == max_sn) & (df["Departure_Time"] == "00:00:00")).sum())
single_stop = int((train_summary["Num_Stops"] < 2).sum())
min_sn_per_train = df.groupby("Train_No")["SN"].min()
starts_not_1 = int((min_sn_per_train != 1).sum())

quality_df = pd.DataFrame([
    ("Exact duplicate rows", exact_dupes),
    ("Duplicate (Train_No, SN) pairs", train_sn_dupes),
    ("Blank/empty cells", blank_counts),
    ("Missing/NaN cells (default pandas reader)", default_na_nulls),
    ("Rows with station code literally 'NAN' (Nanogaon Roa)", int((df["Station_Code"] == "NAN").sum())),
    ("Negative distance values", neg_distance),
    ("Decreasing distance within a train", decreasing_dist),
    ("Consecutive stops with same distance", same_dist),
    ("Non-origin rows with Distance == 0", zero_dist_non_origin),
    ("Invalid Arrival_time format", bad_arr),
    ("Invalid Departure_Time format", bad_dep),
    ("Origin rows (SN=1) with Arrival_time == 00:00:00", origin_arr_zero),
    ("Final stop rows with Departure_Time == 00:00:00", dest_dep_zero),
    ("Trains not starting at SN=1", starts_not_1),
    ("Trains with fewer than 2 stops", single_stop),
], columns=["Check", "Count"])
quality_df.to_csv("outputs/level1_quality_checks.csv", index=False)

print("\nQuality checks:")
print(quality_df.to_string(index=False))
