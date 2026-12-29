import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs/charts", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)

df = pd.read_csv("outputs/level2_cleaned_trains_ml.csv")

fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=180)
sc = ax.scatter(
    df["total_distance_km"],
    df["journey_duration_hrs"],
    c=df["num_stops"],
    cmap="viridis",
    alpha=0.5,
    s=18,
    edgecolors="none",
)
m, b = np.polyfit(df["total_distance_km"], df["journey_duration_hrs"], 1)
xs = np.linspace(df["total_distance_km"].min(), df["total_distance_km"].max(), 100)
ax.plot(xs, m * xs + b, color="#D97706", linestyle="--", linewidth=2, label=f"Trendline (y = {m:.4f}x + {b:.2f})")
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Number of Stops")
ax.set_title("Total Distance vs. Journey Duration")
ax.set_xlabel("Total Distance (km)")
ax.set_ylabel("Journey Duration (hours)")
ax.legend(frameon=True, facecolor="white")
sns.despine()
plt.tight_layout()
plt.savefig("outputs/charts/level3_distance_vs_duration.png", dpi=180)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=180)
axes[0].scatter(df["num_stops"], df["journey_duration_hrs"], color="#0D9488", alpha=0.45, s=16, edgecolors="none")
m2, b2 = np.polyfit(df["num_stops"], df["journey_duration_hrs"], 1)
xs2 = np.linspace(df["num_stops"].min(), df["num_stops"].max(), 100)
axes[0].plot(xs2, m2 * xs2 + b2, color="#1E293B", linestyle="--", linewidth=1.8, label=f"Slope: {m2:.2f} hrs/stop")
axes[0].set_title("Stops vs. Journey Duration")
axes[0].set_xlabel("Total Stops")
axes[0].set_ylabel("Journey Duration (hours)")
axes[0].legend(frameon=True, facecolor="white")

bins = [0, 5, 15, 30, 50, np.inf]
labels = ["2-5", "6-15", "16-30", "31-50", "51+"]
df["stop_bucket"] = pd.cut(df["num_stops"], bins=bins, labels=labels)
sns.boxplot(data=df, x="stop_bucket", y="journey_duration_hrs", order=labels, color="#93C5FD", ax=axes[1], showfliers=False)
axes[1].set_title("Duration by Stop Group (outliers hidden)")
axes[1].set_xlabel("Stops Group")
axes[1].set_ylabel("Journey Duration (hours)")

sns.despine()
plt.tight_layout()
plt.savefig("outputs/charts/level3_stops_vs_duration.png", dpi=180)
plt.close()

corr_cols = [
    "journey_duration_min", "total_distance_km", "num_stops",
    "intermediate_stops", "avg_stop_gap_km", "total_halt_min",
    "dep_hour", "fare_SL", "fare_3A", "days_crossed",
]
corr_mat = df[corr_cols].corr().round(3)
corr_mat.to_csv("outputs/level3_correlation_matrix.csv")

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=180, gridspec_kw={"width_ratios": [1.35, 1]})
sns.heatmap(
    corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,
    linewidths=0.5, linecolor="white", annot_kws={"size": 7.5}, ax=axes[0],
)
axes[0].set_title("Correlation Heatmap")

target_corr = corr_mat["journey_duration_min"].drop("journey_duration_min").sort_values()
bar_colors = ["#2563EB" if v >= 0 else "#D97706" for v in target_corr.values]
bars = axes[1].barh(target_corr.index, target_corr.values, color=bar_colors)
for bar, v in zip(bars, target_corr.values):
    offset = 0.02 if v >= 0 else -0.02
    ha = "left" if v >= 0 else "right"
    axes[1].text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", ha=ha, fontsize=8)
axes[1].axvline(0, color="#1E293B", linewidth=0.9)
axes[1].set_xlim(-0.2, 1.16)
axes[1].set_title("Correlation with Duration (min)")
axes[1].set_xlabel("Pearson r")

sns.despine()
plt.tight_layout()
plt.savefig("outputs/charts/level3_correlation_heatmap.png", dpi=180)
plt.close()

pivot_stops = pd.pivot_table(
    df,
    index=["Train_No", "Start_Station_Code", "End_Station_Code"],
    values=["num_stops", "total_distance_km", "journey_duration_hrs"],
    aggfunc={"num_stops": "max", "total_distance_km": "max", "journey_duration_hrs": "mean"},
).reset_index().sort_values("num_stops", ascending=False).round(2)
pivot_stops.to_csv("outputs/level3_stops_pivot_table.csv", index=False)

bucket_summary = df.groupby("stop_bucket", observed=True)["journey_duration_hrs"].agg(["count", "mean", "median", "min", "max"]).round(2)
bucket_summary.to_csv("outputs/level3_stop_bucket_summary.csv")

print("Distance slope (hrs/km):", round(m, 5), "intercept:", round(b, 3))
print("Stops slope (hrs/stop):", round(m2, 3), "intercept:", round(b2, 3))
print("\nCorrelations with journey_duration_min:")
print(target_corr.sort_values(ascending=False).to_string())
print("\nStop bucket summary:")
print(bucket_summary.to_string())
