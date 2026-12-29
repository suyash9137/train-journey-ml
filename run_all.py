import subprocess
import sys

scripts = [
    "level1_understanding_data.py",
    "level2_cleaning_features.py",
    "level3_feature_analysis.py",
    "level4_model_training.py",
    "level5_model_comparison.py",
]

for script in scripts:
    print(f"\nRunning {script}...")
    subprocess.run([sys.executable, script], check=True)

print("\nDone. Launch app with: streamlit run level6_streamlit_app.py")
