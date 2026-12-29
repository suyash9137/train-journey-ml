import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Train Journey Time Predictor", layout="wide")

MODEL_PATH = os.path.join("models", "best_train_duration_model.joblib")
META_PATH = os.path.join("models", "model_metadata.json")
TRAINS_PATH = os.path.join("outputs", "level2_cleaned_trains_ml.csv")
TEST_PREDS_PATH = os.path.join("outputs", "level5_best_model_test_predictions.csv")

def format_time(minutes):
    minutes = max(0.0, float(minutes))
    hrs = int(minutes // 60)
    mins = int(round(minutes % 60))
    if mins == 60:
        hrs += 1
        mins = 0
    return f"{hrs}h {mins:02d}m"

@st.cache_resource
def load_data():
    if not os.path.exists(TRAINS_PATH):
        return None, None, None, None
    trains_df = pd.read_csv(TRAINS_PATH)
    test_preds = pd.read_csv(TEST_PREDS_PATH) if os.path.exists(TEST_PREDS_PATH) else None
    if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            with open(META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return model, meta, trains_df, test_preds
        except Exception as err:
            st.warning(f"Retraining locally due to package mismatch: {err}")
    feat_cols = ["total_distance_km", "num_stops", "avg_stop_gap_km", "dep_hour"]
    X = trains_df[feat_cols]
    y = trains_df["journey_duration_min"]
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=42)
    model = RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    meta = {"best_model_name": "Random Forest (4 features)", "feature_columns": feat_cols, "metrics": {}}
    test_preds = trains_df.loc[X_te.index, ["Train_No", "Start_Station_Code", "End_Station_Code", "total_distance_km", "num_stops", "journey_duration_min"]].copy()
    test_preds["predicted_duration_min"] = model.predict(X_te)
    return model, meta, trains_df, test_preds

def main():
    st.title("Train Journey Time Prediction System")
    st.caption("Sysslan IT Solutions Internship | Level 6")

    model, meta, trains_df, test_preds = load_data()
    if model is None:
        st.error("Run python run_all.py first to generate outputs and the saved model.")
        st.stop()

    feat_cols = meta["feature_columns"]
    metrics = meta.get("metrics", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", meta["best_model_name"])
    c2.metric("Trains Used", f"{len(trains_df):,}")
    c3.metric("Test MAE", f"{metrics.get('MAE_hrs')} hrs" if metrics.get("MAE_hrs") is not None else "N/A")
    c4.metric("Test R2", f"{metrics.get('R2_Score')}" if metrics.get("R2_Score") is not None else "N/A")

    tab1, tab2 = st.tabs(["Predict Journey", "Compare Real Trains"])

    with tab1:
        left, right = st.columns([1, 1.4])
        with left:
            distance_km = st.number_input("Total Distance (km)", min_value=5.0, max_value=5000.0, value=650.0, step=10.0)
            num_stops = st.slider("Total Stops", min_value=2, max_value=120, value=18)
            dep_hour = st.slider("Departure Hour (24-hr)", min_value=0, max_value=23, value=21)

            row = {
                "total_distance_km": distance_km,
                "num_stops": num_stops,
                "avg_stop_gap_km": distance_km / max(num_stops - 1, 1),
                "dep_hour": float(dep_hour),
            }
            X_in = pd.DataFrame([[row[c] for c in feat_cols]], columns=feat_cols)
            pred_min = max(1.0, float(model.predict(X_in)[0]))
            avg_spd = distance_km / (pred_min / 60.0)

        with right:
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Time", format_time(pred_min))
            r2.metric("Minutes", f"{pred_min:,.0f} min")
            r3.metric("Avg Speed", f"{avg_spd:.1f} km/h")

            if test_preds is not None and len(test_preds) > 0:
                fig, ax = plt.subplots(figsize=(6.8, 3.9))
                ax.scatter(test_preds["journey_duration_min"] / 60.0, test_preds["predicted_duration_min"] / 60.0, alpha=0.4, color="#2563EB", s=18, label="Test trains")
                lo = min((test_preds["journey_duration_min"] / 60.0).min(), (test_preds["predicted_duration_min"] / 60.0).min())
                hi = max((test_preds["journey_duration_min"] / 60.0).max(), (test_preds["predicted_duration_min"] / 60.0).max())
                ax.plot([lo, hi], [lo, hi], color="#D97706", linestyle="--", linewidth=1.6, label="y = x")
                ax.axhline(pred_min / 60.0, color="#0D9488", linestyle=":", linewidth=2.0, label=f"Your prediction ({pred_min/60.0:.2f} hrs)")
                ax.set_xlabel("Actual Duration (hours)")
                ax.set_ylabel("Predicted Duration (hours)")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)

    with tab2:
        chosen = st.selectbox("Pick Train Number", trains_df["Train_No"].astype(str).tolist())
        trow = trains_df[trains_df["Train_No"].astype(str) == chosen].iloc[0]
        X_row = pd.DataFrame([[trow[c] for c in feat_cols]], columns=feat_cols)
        pred_t = float(model.predict(X_row)[0])
        act_t = float(trow["journey_duration_min"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Route", f"{trow['Start_Station_Code']} -> {trow['End_Station_Code']}")
        m2.metric("Actual", format_time(act_t))
        m3.metric("Predicted", format_time(pred_t))
        m4.metric("Difference", f"{pred_t - act_t:+.0f} min")

        fig2, ax2 = plt.subplots(figsize=(6.0, 2.6))
        ax2.barh(["Actual", "Predicted"], [act_t / 60.0, pred_t / 60.0], color=["#334155", "#0D9488"], height=0.5)
        ax2.set_xlabel("Hours")
        ax2.set_title(f"Train {chosen} ({int(trow['total_distance_km'])} km, {int(trow['num_stops'])} stops)")
        for idx, val in enumerate([act_t / 60.0, pred_t / 60.0]):
            ax2.text(val + 0.15, idx, f"{val:.2f} hrs", va="center")
        ax2.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)

        if test_preds is not None:
            st.dataframe(test_preds.head(25), use_container_width=True)

if __name__ == "__main__":
    main()
