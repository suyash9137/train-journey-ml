import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

os.makedirs("outputs/charts", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=0.95)

df = pd.read_csv("outputs/level2_cleaned_trains_ml.csv")
feature_cols = ["total_distance_km", "num_stops", "avg_stop_gap_km", "dep_hour"]
X = df[feature_cols]
y = df["journey_duration_min"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae_min = mean_absolute_error(y_test, y_pred)
rmse_min = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

metrics_df = pd.DataFrame([{
    "Model": "Linear Regression (4 route features)",
    "Train_Rows": len(X_train),
    "Test_Rows": len(X_test),
    "MAE_min": round(mae_min, 2),
    "RMSE_min": round(rmse_min, 2),
    "MAE_hrs": round(mae_min / 60.0, 2),
    "RMSE_hrs": round(rmse_min / 60.0, 2),
    "R2_Score": round(r2, 4),
}])
metrics_df.to_csv("outputs/level4_metrics.csv", index=False)

coef_df = pd.DataFrame({"Feature": feature_cols, "Coefficient_min": model.coef_.round(4)})
coef_df.to_csv("outputs/level4_coefficients.csv", index=False)

preds_df = pd.DataFrame({
    "Actual_min": y_test.values,
    "Predicted_min": np.round(y_pred, 2),
    "Error_min": np.round(y_test.values - y_pred, 2),
    "Actual_hrs": np.round(y_test.values / 60.0, 2),
    "Predicted_hrs": np.round(y_pred / 60.0, 2),
})
preds_df.to_csv("outputs/level4_predictions.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=180)
act_h = y_test.values / 60.0
pred_h = y_pred / 60.0
lo = min(act_h.min(), pred_h.min())
hi = max(act_h.max(), pred_h.max())
axes[0].scatter(act_h, pred_h, color="#2563EB", alpha=0.45, s=16, edgecolors="none")
axes[0].plot([lo, hi], [lo, hi], color="#D97706", linestyle="--", linewidth=2, label="y = x")
axes[0].set_title(f"Actual vs. Predicted (R2 = {r2:.4f})")
axes[0].set_xlabel("Actual Duration (hours)")
axes[0].set_ylabel("Predicted Duration (hours)")
axes[0].legend(frameon=True, facecolor="white")

res_h = (y_test.values - y_pred) / 60.0
axes[1].scatter(pred_h, res_h, color="#0D9488", alpha=0.45, s=16, edgecolors="none")
axes[1].axhline(0, color="#D97706", linestyle="--", linewidth=1.8)
axes[1].set_title("Residuals (Actual - Predicted)")
axes[1].set_xlabel("Predicted Duration (hours)")
axes[1].set_ylabel("Error (hours)")

sns.despine()
plt.tight_layout()
plt.savefig("outputs/charts/level4_actual_vs_predicted.png", dpi=180)
plt.close()

print("Intercept (min):", round(model.intercept_, 2))
print(coef_df.to_string(index=False))
print("\nMetrics:")
print(metrics_df.to_string(index=False))
