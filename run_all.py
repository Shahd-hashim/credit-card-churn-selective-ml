"""Run the complete ML pipeline: preprocessing, EDA, baselines, final model, audited CV, and selective-prediction pilot.

From the project root: python run_all.py
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
steps = [
    ("preprocess.py", SRC),
    ("eda.py", SRC),
    ("train_baseline.py", SRC),  # retained historical baseline (SMOTE results exploratory)
    ("final_model.py", SRC),
    ("audited_baselines.py", SRC),  # fold-fitted preprocessing + SMOTENC
    ("dependency_selective.py", SRC),  # controlled information-loss pilot
]
for script, cwd in steps:
    print(f"\n=== Running {script} ===", flush=True)
    subprocess.run([sys.executable, str(cwd / script)], cwd=cwd, check=True)
print("\nAll project stages completed. See docs/, results/ and models/.")
