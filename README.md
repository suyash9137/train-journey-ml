# Train Journey Time Prediction System

Sysslan IT Solutions ML Internship (Levels 1 to 6) by Suyash Vijay Thorat.

## How to run
1. Install packages if needed: `pip install -r requirements.txt`
2. Run Levels 1 to 5: `python run_all.py` (outputs and charts are already generated inside `outputs/` and `models/`)
3. Open the Level 6 web app: `streamlit run level6_streamlit_app.py`

## Files
- `data/Dataset1.csv` - full Indian Railways schedule dataset (186,074 rows, 11,113 trains)
- `level1_understanding_data.py` to `level6_streamlit_app.py` - one script per level
- `notebooks/` - matching `.ipynb` notebooks for Levels 1 to 5
- `outputs/` and `outputs/charts/` - CSV tables and generated plots
- `models/` - saved Random Forest model and metadata JSON
- `reports/Sysslan_Train_Journey_ML_Report-v2.docx` - final report with all real metrics and charts
