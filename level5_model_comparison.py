import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

os.makedirs("outputs/charts", exist_ok=True)
os.makedirs("models", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)

def score_model(name, features, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "Model": name,
        "Num_Features": len(features),
        "Features_Used": ", ".join(features),
        "MAE_min": round(mae, 2),
        "RMSE_min": round(rmse, 2),
        "MAE_hrs": round(mae / 60.0, 2),
        "RMSE_hrs": round(rmse / 60.0, 2),
        "R2_Score": round(r2, 4),
    }

df = pd.read_csv("outputs/level2_cleaned_trains_ml.csv")
y = df["journey_duration_min"]
train_idx, test_idx = train_test_split(df.index, test_size=0.20, random_state=42)
y_train, y_test = y.loc[train_idx], y.loc[test_idx]

feat_basic = ["total_distance_km"]
m_basic = LinearRegression().fit(df.loc[train_idx, feat_basic], y_train)
pred_basic = m_basic.predict(df.loc[test_idx, feat_basic])

feat_multi = ["total_distance_km", "num_stops", "avg_stop_gap_km", "dep_hour"]
X_tr = df.loc[train_idx, feat_multi]
X_te = df.loc[test_idx, feat_multi]

m_multi_lr = LinearRegression().fit(X_tr, y_train)
pred_multi_lr = m_multi_lr.predict(X_te)

m_rf = RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)
m_rf.fit(X_tr, y_train)
pred_rf = m_rf.predict(X_te)

results_df = pd.DataFrame([
    score_model("Basic Linear Reg (1 feature)", feat_basic, y_test, pred_basic),
    score_model("Multi-Feature Linear Reg (4 features)", feat_multi, y_test, pred_multi_lr),
    score_model("Random Forest (4 features)", feat_multi, y_test, pred_rf),
])
results_df.to_csv("outputs/level5_model_comparison.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=180)
labels = ["Basic LR\n(1 feature)", "Multi-Feature\nLinear Reg", "Random Forest\n(4 features)"]
x = np.arange(len(labels))
w = 0.34
b1 = axes[0].bar(x - w / 2, results_df["MAE_hrs"], w, label="MAE (hrs)", color="#2563EB")
b2 = axes[0].bar(x + w / 2, results_df["RMSE_hrs"], w, label="RMSE (hrs)", color="#0D9488")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].set_ylabel("Error (hours)")
axes[0].set_title("MAE and RMSE Comparison")
axes[0].legend(frameon=True, facecolor="white")

act_h = y_test.values / 60.0
axes[1].scatter(act_h, pred_basic / 60.0, alpha=0.25, color="#64748B", s=14, label="Basic LR (1 feature)")
axes[1].scatter(act_h, pred_multi_lr / 60.0, alpha=0.35, color="#2563EB", s=14, label="Multi-Feature LR")
axes[1].scatter(act_h, pred_rf / 60.0, alpha=0.45, color="#0D9488", s=16, label="Random Forest")
lo = min(act_h.min(), pred_basic.min() / 60.0)
hi = max(act_h.max(), pred_basic.max() / 60.0)
axes[1].plot([lo, hi], [lo, hi], color="#D97706", linestyle="--", linewidth=1.8, label="y = x")
axes[1].set_title("Actual vs. Predicted Overlay")
axes[1].set_xlabel("Actual Duration (hours)")
axes[1].set_ylabel("Predicted Duration (hours)")
axes[1].legend(frameon=True, facecolor="white", fontsize=8)

sns.despine()
plt.tight_layout()
plt.savefig("outputs/charts/level5_model_comparison.png", dpi=180)
plt.close()

importances = pd.Series(m_rf.feature_importances_, index=feat_multi).sort_values()
imp_df = importances.sort_values(ascending=False).mul(100).round(2).reset_index()
imp_df.columns = ["Feature", "Importance_Pct"]
imp_df.to_csv("outputs/level5_feature_importance.csv", index=False)

fig, ax = plt.subplots(figsize=(7.4, 3.4), dpi=180)
bars = ax.barh(importances.index, importances.values * 100, color="#0D9488")
for bar, v in zip(bars, importances.values * 100):
    ax.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
ax.set_xlim(0, 114)
ax.set_xlabel("Relative Importance (%)")
ax.set_title("Random Forest Feature Importance")
sns.despine()
plt.tight_layout()
plt.savefig("outputs/charts/level5_feature_importance.png", dpi=180)
plt.close()

best_row = results_df.sort_values("RMSE_min", ascending=True).iloc[0]
best_name = best_row["Model"]
model_map = {
    "Basic Linear Reg (1 feature)": (m_basic, feat_basic, pred_basic),
    "Multi-Feature Linear Reg (4 features)": (m_multi_lr, feat_multi, pred_multi_lr),
    "Random Forest (4 features)": (m_rf, feat_multi, pred_rf),
}
best_model, best_features, best_preds = model_map[best_name]
joblib.dump(best_model, "models/best_train_duration_model.joblib")

meta = {
    "best_model_name": best_name,
    "feature_columns": best_features,
    "metrics": best_row.to_dict(),
    "n_train": int(len(train_idx)),
    "n_test": int(len(test_idx)),
}
with open("models/model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

test_out = df.loc[test_idx, ["Train_No", "Start_Station_Code", "End_Station_Code", "total_distance_km", "num_stops", "journey_duration_min"]].copy()
test_out["predicted_duration_min"] = np.round(best_preds, 2)
test_out["abs_error_min"] = np.round(np.abs(test_out["journey_duration_min"] - test_out["predicted_duration_min"]), 2)
test_out.to_csv("outputs/level5_best_model_test_predictions.csv", index=False)

sample_tests = [
    ("Short Regional", 120, 5, 9),
    ("Overnight Express", 650, 18, 21),
    ("Long-Haul Trunk", 1500, 28, 17),
    ("Superfast Corridor", 2200, 22, 16),
]
sample_rows = []
for name, dist, stops, hr in sample_tests:
    row = {
        "total_distance_km": dist,
        "num_stops": stops,
        "avg_stop_gap_km": dist / max(stops - 1, 1),
        "dep_hour": float(hr),
    }
    pred_min = float(best_model.predict(pd.DataFrame([row])[best_features])[0])
    sample_rows.append({
        "Scenario": name,
        "Distance_km": dist,
        "Stops": stops,
        "Dep_Hour": f"{hr:02d}:00",
        "Predicted_min": round(pred_min, 1),
        "Predicted_Time": f"{int(pred_min // 60)}h {int(round(pred_min % 60)):02d}m",
        "Avg_Speed_kmph": round(dist / (pred_min / 60.0), 1),
    })
sample_df = pd.DataFrame(sample_rows)
sample_df.to_csv("outputs/level5_sample_user_tests.csv", index=False)

print(results_df.drop(columns=["Features_Used"]).to_string(index=False))
print("\nBest model:", best_name)
print("\nFeature importance:")
print(imp_df.to_string(index=False))
print("\nSample user tests:")
print(sample_df.to_string(index=False))
print("\nWorst 5 test-set errors:")
print(test_out.sort_values("abs_error_min", ascending=False).head(5).to_string(index=False))
