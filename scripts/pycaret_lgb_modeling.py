#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================================
# Automated ML Pipeline utilizing PyCaret (LightGBM Regression & Tuning)
#
# ACADEMIC & REPRESENTATIVE REFERENCE USE ONLY
#
# IMPORTANT NOTICE & DISCLAIMER:
# This script serves as a conceptual, representative sample to demonstrate 
# the automated machine learning (AutoML) tuning, stratified evaluation, and 
# regression inference workflow. To execute this script successfully, you must 
# customize the input directories, feature namespaces, validation partitions, 
# and execution arguments to conform to your local file system structure 
# and workstation specifications.
#
# COPYRIGHT & AI-ASSISTANCE DISCLAIMER (LEGAL NOTICE):
# 1. AI-Assisted Generation & Verification:
#    This software was developed, refactored, and optimized with the assistance 
#    of advanced generative artificial intelligence systems. The structural and 
#    computational components have been subjected to verification protocols to 
#    preclude the inclusion of copyrighted or protected intellectual property.
#
# 2. Intellectual Property & Academic Fair Use:
#    The code herein is provided as an open-source, representative reference 
#    implementation for academic, research, and non-commercial exploration. 
#    No proprietary or third-party proprietary source code has been infringed, 
#    replicated, or illegally integrated.
#
# 3. Disclaimer of Warranty & Indemnity (Use at Your Own Risk):
#    THIS SOFTWARE IS PROVIDED "AS IS" AND "WITH ALL FAULTS," WITHOUT WARRANTY 
#    OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES 
#    OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT. 
#    IN NO EVENT SHALL THE AUTHORS, CONTRIBUTORS, OR COPYRIGHT HOLDERS BE LIABLE 
#    FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, 
#    TORT, OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE 
#    OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
#    ANY REUSE, REDISTRIBUTION, SUBSEQUENT MODIFICATION, OR PORTING OF THIS CODE 
#    BY THE USER IS ENTIRELY AT THE USER'S OWN RISK AND SOLE RESPONSIBILITY. 
#    THE USER AGREES TO INDEMNIFY AND HOLD HARMLESS THE AUTHORS AND ASSISTING AI 
#    DEVELOPERS FROM ANY AND ALL LEGAL OR FINANCIAL LIABILITIES ARISING THEREFROM.
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import datetime
import json
import argparse
import logging
import random
import time
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from pycaret.regression import (
    setup,
    create_model,
    tune_model,
    finalize_model,
    predict_model,
    pull,
    save_model,
)

# -------------------------
# CLI
# -------------------------
parser = argparse.ArgumentParser(description="Phase2 Final LGBM (leak-safe) with PyCaret - strict I/O")
parser.add_argument("--base-dir", type=str, default=".")
parser.add_argument("--run-name", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--n-jobs", type=int, default=4)
parser.add_argument("--use-gpu", action="store_true")
parser.add_argument("--tune-iters-stage1", type=int, default=10)
parser.add_argument("--tune-iters-stage2", type=int, default=50)
args = parser.parse_args()

BASE_DIR = Path(args.base_dir)
RUN_NAME = args.run_name or f"Phase2_Final_LGBM_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUT_DIR = BASE_DIR / "Modeling_Result" / RUN_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

# logging
log_file = OUT_DIR / "run.log"
logging.basicConfig(filename=str(log_file), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
console.setFormatter(formatter)
logging.getLogger().addHandler(console)
logging.info("Starting run: %s", RUN_NAME)

SEED = int(args.seed)
np.random.seed(SEED)
random.seed(SEED)

ID_COL = "id"
TARGET = "target"
SMILES_COL = "smiles"
SPLIT_COL = "split"

# -------------------------
# Required File Paths (please customize as needed for your specific directory layout)
# -------------------------
TRAIN_AND_VALID = BASE_DIR / "data" / "processed" / "train_and_valid_Phase2_4Final_Modeling.csv"
TEST_FIXED = BASE_DIR / "data" / "processed" / "test_Phase2_4Final_Modeling.csv"

def safe_read_csv(path):
    if not Path(path).exists():
        logging.error("File not found: %s", path)
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False)

def feature_only(df, feature_cols):
    return df[feature_cols].copy()

def get_pred_array(model, X, feature_cols):
    X_in = X[feature_cols].copy()
    pred = predict_model(model, data=X_in)
    if "prediction_label" in pred.columns:
        return pred["prediction_label"].values
    if "Label" in pred.columns:
        return pred["Label"].values
    num_cols = pred.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        raise ValueError(f"Target prediction column not found: {pred.columns.tolist()}")
    return pred[num_cols[0]].values

# -------------------------
# Input File Validation
# -------------------------
if not TRAIN_AND_VALID.exists():
    logging.error("Required file missing: %s", TRAIN_AND_VALID)
    raise FileNotFoundError(f"Required file not found: {TRAIN_AND_VALID}")

if not TEST_FIXED.exists():
    logging.error("Required test file missing: %s", TEST_FIXED)
    raise FileNotFoundError(f"Required test file not found: {TEST_FIXED}")

# -------------------------
# Load Data
# -------------------------
tv_df = safe_read_csv(TRAIN_AND_VALID)
test_df = safe_read_csv(TEST_FIXED)

# Split Dataset into Train/Valid sets (Required)
if SPLIT_COL not in tv_df.columns:
    logging.error("split column not found in train_and_valid file.")
    raise ValueError("split column not found in train_and_valid file.")
train_df = tv_df[tv_df[SPLIT_COL].astype(str).str.lower() == "train"].copy().reset_index(drop=True)
valid_df = tv_df[tv_df[SPLIT_COL].astype(str).str.lower() == "valid"].copy().reset_index(drop=True)

# Required Columns Validation
if TARGET not in train_df.columns:
    logging.error("target column missing in train data.")
    raise ValueError("target column missing in train data.")
if ID_COL not in train_df.columns:
    logging.error("id column missing in train data.")
    raise ValueError("id column missing in train data.")
if ID_COL not in test_df.columns:
    logging.error("id column missing in test data.")
    raise ValueError("id column missing in test data.")

# target numeric
train_df[TARGET] = pd.to_numeric(train_df[TARGET], errors="coerce")
train_df = train_df.dropna(subset=[TARGET]).reset_index(drop=True)
if TARGET in valid_df.columns:
    valid_df[TARGET] = pd.to_numeric(valid_df[TARGET], errors="coerce")
    valid_df = valid_df.dropna(subset=[TARGET]).reset_index(drop=True)

# feature cols
feature_cols = [c for c in train_df.columns if c.startswith("fp_")]
feature_cols = [c for c in feature_cols if c in test_df.columns]
if len(feature_cols) == 0:
    logging.error("No fp_ features found in both train and test.")
    raise ValueError("No fp_ features found in both train and test.")

# numeric conversion and fillna
for c in feature_cols:
    train_df[c] = pd.to_numeric(train_df[c], errors="coerce").fillna(0)
    test_df[c] = pd.to_numeric(test_df[c], errors="coerce").fillna(0)
    if c in valid_df.columns:
        valid_df[c] = pd.to_numeric(valid_df[c], errors="coerce").fillna(0)

# drop zero-only columns
zero_cols = [c for c in feature_cols if train_df[c].eq(0).all()]
if zero_cols:
    logging.info("Dropping %d zero-only feature columns.", len(zero_cols))
    train_df = train_df.drop(columns=zero_cols)
    test_df = test_df.drop(columns=[c for c in zero_cols if c in test_df.columns])
    valid_df = valid_df.drop(columns=[c for c in zero_cols if c in valid_df.columns])
    feature_cols = [c for c in feature_cols if c not in zero_cols]

pd.DataFrame([{
    "train_rows": len(train_df),
    "valid_rows": len(valid_df),
    "test_rows": len(test_df),
    "feature_count": len(feature_cols),
}]).to_csv(OUT_DIR / "01_data_summary.csv", index=False)

# -------------------------
# External CV on train only
# -------------------------
X_cv = train_df[feature_cols].copy()
y_cv = train_df[TARGET].values

try:
    y_bins = pd.qcut(y_cv, q=5, labels=False, duplicates='drop')
    if len(np.unique(y_bins)) >= 2:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        split_iter = cv.split(X_cv, y_bins)
    else:
        raise Exception("qcut produced <2 bins")
except Exception:
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    split_iter = cv.split(X_cv, y_cv)

def run_setup(df_data, session_id=42, fold=3, verbose=False):
    setup(
        data=df_data,
        target=TARGET,
        session_id=session_id,
        train_size=0.9,
        fold=fold,
        fold_strategy="kfold",
        preprocess=True,
        normalize=False,
        remove_multicollinearity=True,
        multicollinearity_threshold=0.95,
        feature_selection=False,
        n_jobs=args.n_jobs,
        use_gpu=args.use_gpu,
        html=False,
        log_experiment=False,
        verbose=verbose,
    )

EXTERNAL_FOLDS = 5
fold_metrics = []
best_param_tables = []

for fold, (tr_idx, va_idx) in enumerate(split_iter):
    logging.info("External fold %d start", fold)
    fold_train = train_df.iloc[tr_idx].reset_index(drop=True)
    fold_valid = train_df.iloc[va_idx].reset_index(drop=True)

    fold_train_setup = feature_only(fold_train, feature_cols).copy()
    fold_train_setup[TARGET] = fold_train[TARGET].values

    run_setup(fold_train_setup, session_id=SEED + fold, fold=3, verbose=False)
    base = create_model("lightgbm", force_row_wise=True, verbosity=-1, n_estimators=1000)

    stage1 = tune_model(base, optimize="MAE", n_iter=args.tune_iters_stage1, fold=3, choose_better=True)
    stage2 = tune_model(stage1, optimize="MAE", n_iter=args.tune_iters_stage2, fold=3, choose_better=True)

    best_tbl = pull().copy()
    best_tbl.insert(0, "fold", fold)
    best_tbl.to_csv(OUT_DIR / f"best_params_fold{fold}.csv", index=False)
    best_param_tables.append(best_tbl)

    final_fold_model = finalize_model(stage2)
    pred_vals = get_pred_array(final_fold_model, fold_valid, feature_cols)
    fold_metrics.append({
        "fold": fold,
        "MAE": mean_absolute_error(fold_valid[TARGET].values, pred_vals),
        "MSE": mean_squared_error(fold_valid[TARGET].values, pred_vals),
        "RMSE": mean_squared_error(fold_valid[TARGET].values, pred_vals, squared=False),
        "R2": r2_score(fold_valid[TARGET].values, pred_vals),
    })
    try:
        save_model(final_fold_model, OUT_DIR / f"model_fold{fold}")
    except Exception as e:
        logging.warning("Failed to save fold model %d: %s", fold, e)

pd.DataFrame(fold_metrics).to_csv(OUT_DIR / "04_fold_metrics_train_only.csv", index=False)

# -------------------------
# Select representative params (simple strategy)
# -------------------------
parsed = []
for tbl in best_param_tables:
    if "Parameter" in tbl.columns and "Value" in tbl.columns:
        d = {row["Parameter"]: row["Value"] for _, row in tbl.iterrows()}
        parsed.append(d)
best_params_selected = parsed[-1] if parsed else {}

with open(OUT_DIR / "best_params_selected.json", "w") as f:
    json.dump(best_params_selected, f, indent=2)
logging.info("Selected params: %s", best_params_selected)

# -------------------------
# External valid evaluation
# -------------------------
if len(valid_df) > 0:
    run_setup(pd.concat([feature_only(train_df, feature_cols), pd.Series(train_df[TARGET].values, name=TARGET)], axis=1), session_id=SEED, fold=3, verbose=False)
    try:
        model_fixed = create_model("lightgbm", force_row_wise=True, verbosity=-1, n_estimators=1000, **best_params_selected)
    except Exception:
        model_fixed = create_model("lightgbm", force_row_wise=True, verbosity=-1, n_estimators=1000)
    model_fixed = finalize_model(model_fixed)
    pred_valid = get_pred_array(model_fixed, valid_df, feature_cols)
    pd.DataFrame({"id": valid_df[ID_COL].values, "target": valid_df[TARGET].values, "pred": pred_valid}).to_csv(OUT_DIR / "06_valid_predictions.csv", index=False)
    pd.DataFrame([{"set": "External_Valid",
                   "MAE": mean_absolute_error(valid_df[TARGET].values, pred_valid),
                   "MSE": mean_squared_error(valid_df[TARGET].values, pred_valid),
                   "RMSE": mean_squared_error(valid_df[TARGET].values, pred_valid, squared=False),
                   "R2": r2_score(valid_df[TARGET].values, pred_valid)}]).to_csv(OUT_DIR / "06b_valid_metrics.csv", index=False)
else:
    logging.warning("No external valid set available; skipping external valid evaluation.")

# -------------------------
# Final training on train + valid (params fixed)
# -------------------------
final_train_all = pd.concat([train_df, valid_df], axis=0, ignore_index=True)
final_train_setup = feature_only(final_train_all, feature_cols).copy()
final_train_setup[TARGET] = final_train_all[TARGET].values

run_setup(final_train_setup, session_id=SEED, fold=5, verbose=False)
try:
    final_base = create_model("lightgbm", force_row_wise=True, verbosity=-1, n_estimators=1000, **best_params_selected)
except Exception:
    final_base = create_model("lightgbm", force_row_wise=True, verbosity=-1, n_estimators=1000)

final_model = finalize_model(final_base)
save_model(final_model, OUT_DIR / "final_lightgbm_fixed")

# -------------------------
# Test prediction and submission
# -------------------------
test_pred = get_pred_array(final_model, test_df, feature_cols)
pred_df = pd.DataFrame({ID_COL: test_df[ID_COL].values, TARGET: test_pred})

# if test has smiles, include; else id,target only
if SMILES_COL in test_df.columns:
    submission = pd.DataFrame({SMILES_COL: test_df[SMILES_COL].values, ID_COL: test_df[ID_COL].values, TARGET: test_pred})
else:
    submission = pred_df.copy()

submission.to_csv(OUT_DIR / "10_submission.csv", index=False)
submission.to_csv(OUT_DIR / "09_final_test_predictions.csv", index=False)

# run info
run_info = {
    "run_name": RUN_NAME,
    "out_dir": str(OUT_DIR),
    "feature_count": int(len(feature_cols)),
    "train_rows": int(len(train_df)),
    "valid_rows": int(len(valid_df)),
    "test_rows": int(len(test_df)),
    "cv_folds": EXTERNAL_FOLDS,
    "seed": SEED,
    "tune_iters_stage1": args.tune_iters_stage1,
    "tune_iters_stage2": args.tune_iters_stage2,
}
with open(OUT_DIR / "run_info.json", "w") as f:
    json.dump(run_info, f, indent=2)

logging.info("Finished run. OUT_DIR: %s", OUT_DIR)
print("OUT_DIR:", OUT_DIR)
print("submission shape:", submission.shape)
print(submission.head())
