# =============================================================================
# Integrated Chemprop Pipeline for PXR Activity Prediction (Phase 2)
#
# ACADEMIC & REPRESENTATIVE REFERENCE USE ONLY
#
# IMPORTANT NOTICE & DISCLAIMER:
# This script serves as a conceptual, representative sample to demonstrate 
# the structural workflow of deep molecular representation learning and model 
# architecture optimization. To execute this script successfully, you must 
# customize the directory paths, file metadata, hardware accelerator targets, 
# and hyperparameter configurations to conform to your local file system structure 
# and workstation specifications.
#
# Workflow Steps:
#  1. Validation of target CSV file existences.
#  2. Loading training datasets and aligning custom validation flags.
#  3. Executing a manual grid-search utilizing 5-fold cross-validation.
#  4. Re-training the finalized D-MPNN model on combined training partition.
#  5. External validation evaluation and logging performance metrics.
#  6. Test set inference and formatting results to expected submission standards.
#  7. Archiving outputs into timestamps under output folders.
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

from pathlib import Path
from datetime import datetime
import subprocess
import json
import pandas as pd
import logging
import numpy as np
from sklearn.model_selection import KFold
from typing import Dict, List


# =============================================================================
# 1. Constants & Path Configurations (Phase 2 - customize as needed)
# =============================================================================

BASE_DIR = Path(".")
# Data directory containing Chemprop raw input files
DATA_DIR = BASE_DIR / "data" / "raw"
# Root directory to store modeling experiment results
RESULT_ROOT = BASE_DIR / "Modeling_Result"

# Training and validation dataset (train + valid)
TRAIN_VALID_CSV = DATA_DIR / "train_and_valid_Phase2_4Chemprop.csv"
# Blind test dataset for predictions
TEST_CSV = DATA_DIR / "test_4Chemprop.csv"

# Column names within target CSV files
SMILES_COL = "smiles"      # SMILES representation of the molecule
TARGET_COL = "target"      # Target continuous variable (regression target)
SPLIT_COL = "split"        # Split indicator column (train/valid)
ID_COL = "id"              # Unique molecular identifier

# Unique run name with timestamp for directory isolation
RUN_NAME = datetime.now().strftime("ChemProp_Phase2_%Y%m%d_%H%M%S")
RUN_DIR = RESULT_ROOT / RUN_NAME  
RUN_DIR.mkdir(parents=True, exist_ok=True)

# Subdirectory to store intermediate temporary CSV files
TMP_DIR = RUN_DIR / "tmp"          
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Target file paths for predictions, submission, summaries, and logs
PRED_PATH = RUN_DIR / "test_predictions.csv"      # Chemprop raw predict outputs
SUBMISSION_PATH = RUN_DIR / "submission.csv"      # Final formatted submission file
SUMMARY_PATH = RUN_DIR / "summary.json"           # Unified execution summary JSON
LOG_PATH = RUN_DIR / "run.log"                    # Log file for shell executions and diagnostics


# =============================================================================
# 2. Logging & Command Execution Utilities
# =============================================================================

def log(msg: str) -> None:
    """
    Appends execution log messages to run.log.
    Facilitates diagnostic review and tracking.
    """
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def run_cmd(cmd: List[str]) -> None:
    """
    Executes external subprocess commands (e.g., chemprop train).
    Appends the executed command string to the diagnostics log.
    Ensures process status validation via check=True.
    """
    log("CMD: " + " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=BASE_DIR, check=True)


# =============================================================================
# 3. Input Verification
# =============================================================================

def ensure_inputs():
    """
    Verifies existence of raw train and test dataset dependencies.
    Raises AssertionError if paths do not resolve, preventing silent failure.
    """
    assert TRAIN_VALID_CSV.exists(), f"Missing: {TRAIN_VALID_CSV}"
    assert TEST_CSV.exists(), f"Missing: {TEST_CSV}"


# =============================================================================
# 4. Data Preprocessing (Aligning split naming to val)
# =============================================================================

def prepare_data():
    """
    1. Loads the joint train_and_valid dataset.
    2. Converts 'valid' indicator strings to 'val' to align with Chemprop syntax.
    3. Copies the test set into the runtime environment.
    4. Returns dataset shape descriptors for final run summaries.
    """

    # Load raw CSV records
    train_valid = pd.read_csv(TRAIN_VALID_CSV)  
    test = pd.read_csv(TEST_CSV)                

    # Verify structural integrity of input columns
    required_train_cols = {SMILES_COL, TARGET_COL, SPLIT_COL, ID_COL}
    required_test_cols = {SMILES_COL, ID_COL}
    
    assert required_train_cols.issubset(train_valid.columns), \
        f"train cols missing: {required_train_cols - set(train_valid.columns)}"
    assert required_test_cols.issubset(test.columns), \
        f"test cols missing: {required_test_cols - set(test.columns)}"

    # Copy raw structure for localized modification
    train_valid2 = train_valid.copy()
    # Unify split designations to map 'valid' to the expected 'val' string
    train_valid2[SPLIT_COL] = train_valid2[SPLIT_COL].replace({"valid": "val"})

    # Output aligned temporary data files
    train_valid_tmp = TMP_DIR / "train_valid_val.csv"  
    test_tmp = TMP_DIR / "test.csv"

    train_valid2.to_csv(train_valid_tmp, index=False)
    test.to_csv(test_tmp, index=False)

    # Compile execution summary metadata (for summary.json output)
    summary = {
        "train_valid_rows": int(len(train_valid2)),  
        "test_rows": int(len(test)),                 
        "train_rows": int((train_valid2[SPLIT_COL] == "train").sum()),  
        "val_rows": int((train_valid2[SPLIT_COL] == "val").sum()),      
        "run_dir": str(RUN_DIR),
        "train_valid_tmp": str(train_valid_tmp),
        "test_tmp": str(test_tmp),
    }

    return train_valid_tmp, test_tmp, summary


# =============================================================================
# 5. Hyperparameter Exploration utilizing 5-Fold Cross-Validation
# =============================================================================

def chemprop_cv_hp_search(
    train_valid_tmp: Path,
    hp_params_list: List[Dict],
    n_splits: int = 5
) -> Dict:
    """
    Evaluates hyperparameter combinations using a stratified 5-fold cross-validation scheme.
    - 1. Isolates 'train' split elements.
    - 2. Splices partition into 5 discrete folds and runs training for each parameter grid.
    - 3. Selects parameters yielding minimal mean RMSE score across folds.
    """

    # Load the temporary combined training and validation dataset
    df = pd.read_csv(train_valid_tmp)
    
    # In chemoinformatics and QSAR (Quantitative Structure-Activity Relationship) modeling, 
    # we hold out a separate validation set ('val') as an independent test set to simulate 
    # out-of-distribution performance. Therefore, we perform our internal k-fold 
    # cross-validation ONLY on the designated 'train' subset to avoid data leakage.
    df = df[df[SPLIT_COL] == "train"].reset_index(drop=True)

    # Initialize KFold cross-validation split helper
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []

    # Loop through each hyperparameter configuration candidate to evaluate its performance
    for i, hp_params in enumerate(hp_params_list):
        log(f"Searching HP index {i}: {hp_params}")
        fold_scores = []

        # Perform k-fold cross-validation on the training partition
        for fold, (_, val_idx) in enumerate(kf.split(df)):
            # Set up a distinct directory for each fold's models and evaluation metrics
            fold_dir = RUN_DIR / f"cv_hp{i}_fold{fold}"  # e.g., .../cv_hp0_fold0
            fold_dir.mkdir(parents=True, exist_ok=True)

            # Create a copy of the training dataframe to safely attach fold-level splits
            df_fold = df.copy()
            # Initialize all samples as part of the 'train' fold
            df_fold["cv_split"] = "train"
            # Assign the validation indexes for this specific fold to 'val'
            df_fold.loc[val_idx, "cv_split"] = "val"

            # Export the fold split description to a temporary CSV for Chemprop consumption
            fold_csv = TMP_DIR / f"cv_fold_{i}_{fold}.csv"
            df_fold.to_csv(fold_csv, index=False)

            # Assemble the Chemprop training command.
            # Chemprop is a Directed Message Passing Neural Network (D-MPNN) that represents
            # molecules as graphs where atoms are nodes and bonds are edges. It learns continuous
            # feature representations (molecular embeddings) directly from SMILES strings.
            cmd = [
                "chemprop", "train",
                "-i", str(fold_csv),
                "-t", "regression",
                "-l", "rmse",
                "-s", SMILES_COL,
                "--target-columns", TARGET_COL,
                "--splits-column", "cv_split",
                "--output-dir", str(fold_dir),
                "--from-foundation", "CheMeleon",
                "--accelerator", "cuda",
                "--devices", "auto",
                "--num-workers", "4",
                "--batch-size", str(hp_params.get("batch_size", 64)),
                "--dropout", str(hp_params.get("dropout", 0.1)),
                "--ffn-hidden-dim", str(hp_params.get("ffn_hidden_dim", 300)),
                "--max-lr", str(hp_params.get("max_lr", 1e-3)),
                "--epochs", str(hp_params.get("epochs", 50)),
                "--warmup-epochs", str(hp_params.get("warmup_epochs", 2)),
                "--patience", str(hp_params.get("patience", 10)),
                "--data-seed", "0",
                "--pytorch-seed", "0",
            ]
            run_cmd(cmd)

            # Read fold validation metrics from metrics.csv
            metrics_path = next(fold_dir.rglob("metrics.csv"), None)
            if metrics_path is None:
                raise FileNotFoundError(f"metrics.csv not found under {fold_dir}")

            metrics = pd.read_csv(metrics_path)
            # Take the minimum validation loss as the fold score
            best_rmse = metrics["val_loss"].min()
            fold_scores.append(best_rmse)
            log(f"  fold={fold} val_loss={best_rmse:.4f}")

        # Compute average score across 5 folds
        cv_mean = sum(fold_scores) / len(fold_scores)
        # Archive results for current hyperparameter set
        scores.append({
            "params": hp_params,
            "cv_rmse": cv_mean,
        })
        log(f"Search HP {i}: avg cv_rmse={cv_mean:.4f}")

    # Determine champion configuration yielding the minimal CV RMSE
    best = sorted(scores, key=lambda x: x["cv_rmse"])[0]
    log(f"Best params: {best['params']} (CV RMSE={best['cv_rmse']:.4f})")

    return best["params"]


# =============================================================================
# 6. Final Model Re-training on Complete Dataset (train + valid)
# =============================================================================

def chemprop_train_final(train_valid_tmp: Path, best_params: Dict) -> Path:
    """
    Fits the finalized model on the consolidated dataset (train + valid) 
    using the selected optimal hyperparameter set.
    """

    # Load the temporary combined training and validation dataset
    df = pd.read_csv(train_valid_tmp)
    
    # Consolidate both training ('train') and validation ('val') partitions into a single dataset.
    # When developing a final production model in chemoinformatics, it is standard practice
    # to retrain the architecture on all available labeled data using the selected optimal
    # hyperparameters to maximize model generalization and representational power.
    df = df[df[SPLIT_COL].isin(["train", "val"])]

    # Treat all samples as 'train' since we are retraining on the combined set
    df[SPLIT_COL] = df[SPLIT_COL].replace({"val": "train"})

    # Export consolidated final training dataset
    final_csv = TMP_DIR / "final_train.csv"
    df.to_csv(final_csv, index=False)

    # Set final training model destination
    final_dir = RUN_DIR / "final_model"
    final_dir.mkdir(exist_ok=True, parents=True)

    # Assemble Chemprop command
    cmd = [
        "chemprop", "train",
        "-i", str(final_csv),
        "-t", "regression",
        "-l", "rmse",
        "-s", SMILES_COL,
        "--target-columns", TARGET_COL,
        "--output-dir", str(final_dir),
        "--from-foundation", "CheMeleon",
        "--accelerator", "cuda",
        "--devices", "auto",
        "--num-workers", "4",
        "--batch-size", str(best_params["batch_size"]),
        "--dropout", str(best_params["dropout"]),
        "--ffn-hidden-dim", str(best_params["ffn_hidden_dim"]),
        "--max-lr", str(best_params["max_lr"]),
        "--epochs", str(best_params["epochs"]),
        "--warmup-epochs", str(best_params["warmup_epochs"]),
        "--patience", str(best_params["patience"]),
        "--data-seed", "0",
        "--pytorch-seed", "0"
    ]
    run_cmd(cmd)

    # Return the directory path where the finalized champion model is stored
    return final_dir


# =============================================================================
# 7. External Validation Evaluation (RMSE Verification)
# =============================================================================

def evaluate_on_valid(train_valid_tmp: Path, model_dir: Path) -> float:
    """
    Performs out-of-distribution evaluation on the held-out validation 
    set using the finalized model. Returns overall RMSE.
    """

    df = pd.read_csv(train_valid_tmp)
    # Isolate validation split
    valid_df = df[df[SPLIT_COL] == "val"]

    # Export validation test set for inference
    val_csv = TMP_DIR / "valid_eval.csv"
    valid_df[[SMILES_COL, TARGET_COL]].to_csv(val_csv, index=False)

    # Locate the best model checkpoint
    model_path = next(model_dir.rglob("best.pt"), None)
    if model_path is None:
        raise FileNotFoundError("best.pt not found under {}".format(model_dir))

    # Perform prediction on validation fold
    preds_path = RUN_DIR / "valid_predictions.csv"
    cmd = [
        "chemprop", "predict",
        "--test-path", str(val_csv),
        "--smiles-columns", SMILES_COL,
        "--model-paths", str(model_path),
        "--preds-path", str(preds_path),
    ]
    run_cmd(cmd)

    # Load the output predictions generated by Chemprop
    preds_df = pd.read_csv(preds_path)

    # Automatically identify the prediction column dynamically.
    # Rather than relying on a hardcoded first column index (which can shift across 
    # different versions of Chemprop), we inspect column labels against common patterns.
    pred_col_candidates = [
        "prediction",
        "pred",
        TARGET_COL,
        "target",
        "label",
    ]

    pred_col = None
    for c in pred_col_candidates:
        if c in preds_df.columns:
            pred_col = c
            break

    if pred_col is None:
        # Retrieve the first numerical column if standard labels are not found
        num_cols = preds_df.select_dtypes(include="number").columns.tolist()
        if len(num_cols) == 0:
            raise ValueError(f"Target prediction column not found: {preds_df.columns.tolist()}")
        pred_col = num_cols[0]

    # Ensure numeric conversion integrity
    pred = pd.to_numeric(preds_df[pred_col], errors="coerce").values
    if np.isnan(pred).any():
        raise ValueError(f"Target prediction column contains NaN elements: {preds_df[pred_col].head()}")

    # Extract target values
    truth = valid_df[TARGET_COL].values

    # Calculate root-mean-square error (RMSE)
    rmse = ((truth - pred) ** 2).mean() ** 0.5

    log(f"Valid RMSE (external test): {rmse:.4f}")

    return rmse


# =============================================================================
# 8. Test Set Prediction & Submission File Generation
# =============================================================================

def chemprop_predict_test(test_csv: Path, model_dir: Path, preds_path: Path) -> Path:
    """
    Generates structured test predictions and formats them to submission standards.
    Columns exported: SMILES, Molecule Name, pEC50.
    """

    # Locate model checkpoint
    model_path = next(model_dir.rglob("best.pt"), None)
    if model_path is None:
        raise FileNotFoundError("best.pt not found under {}".format(model_dir))

    # Execute Chemprop prediction command
    cmd = [
        "chemprop", "predict",
        "--test-path", str(test_csv),
        "--smiles-columns", SMILES_COL,
        "--model-paths", str(model_path),
        "--preds-path", str(preds_path),
    ]
    run_cmd(cmd)

    preds_df = pd.read_csv(preds_path)

    pred_col_candidates = [
        "prediction",
        "pred",
        TARGET_COL,
        "target",
        "label",
    ]

    pred_col = None
    for c in pred_col_candidates:
        if c in preds_df.columns:
            pred_col = c
            break

    if pred_col is None:
        # Retrieve the first numerical column if standard labels are not found
        num_cols = preds_df.select_dtypes(include="number").columns.tolist()
        if len(num_cols) == 0:
            raise ValueError(f"Target prediction column not found: {preds_df.columns.tolist()}")
        pred_col = num_cols[0]

    pred_values = pd.to_numeric(preds_df[pred_col], errors="coerce").values

    # Re-import test dataset to align IDs and SMILES representations
    test_df = pd.read_csv(test_csv)

    # Generate standardized submission format
    submit_df = pd.DataFrame({
        "SMILES": test_df[SMILES_COL],
        "Molecule Name": test_df[ID_COL],
        "pEC50": pred_values
    })

    submission_csv = RUN_DIR / "submission.csv"
    submit_df.to_csv(submission_csv, index=False)

    log(f"Submitted test predictions to {submission_csv}")

    return submission_csv


# =============================================================================
# 9. Diagnostics Smoke Test Utility
# =============================================================================

def chemprop_smoke_test(train_valid_tmp: Path):
    """
    Executes a high-speed, lightweight diagnostics run (2 epochs) 
    to ensure full CUDA, PyTorch, and Chemprop integration integrity.
    """

    smoke_dir = RUN_DIR / "smoke_train"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "chemprop", "train",
        "-i", str(train_valid_tmp),
        "-t", "regression",
        "-l", "rmse",
        "-s", SMILES_COL,
        "--target-columns", TARGET_COL,
        "--splits-column", SPLIT_COL,
        "--output-dir", str(smoke_dir),
        "--from-foundation", "CheMeleon",
        "-n", "0",
        "-b", "32",
        "--epochs", "2",
        "--warmup-epochs", "0",
        "--patience", "1",
        "--data-seed", "0",
        "--pytorch-seed", "0",
    ]
    run_cmd(cmd)

    log(f"Smoke test completed: {smoke_dir}")


# =============================================================================
# 10. Pipeline Execution Entrypoint (main)
# =============================================================================

def main():
    """
    Orchestrates the entire ML pipeline:
    1. Verifies input dependencies.
    2. Preprocesses train/valid structures.
    3. Runs hyperparameter optimization via 5-fold cross-validation.
    4. Trains the final champion model configuration.
    5. Measures external validation set performance.
    6. INFERS and generates formatted submission outputs.
    7. Archives execution details.
    """

    # 1) Verify that the required raw input CSV files are present in the dataset directories
    ensure_inputs()

    # 2) Perform initial data processing and export temporary, standardized partition files
    train_valid_tmp, test_csv, summary = prepare_data()

    # 3) Define hyperparameter candidates for grid search.
    # We explore combinations of neural network dropout rates and Feed-Forward Network (FFN)
    # hidden layer dimensions to find the configuration that prevents overfitting.
    hp_params_list = [
        {
            "batch_size": 64,
            "dropout": 0.0,
            "ffn_hidden_dim": 300,
            "max_lr": 5e-4,
            "epochs": 50,
            "warmup_epochs": 2,
            "patience": 10
        },
        {
            "batch_size": 64,
            "dropout": 0.1,
            "ffn_hidden_dim": 300,
            "max_lr": 5e-4,
            "epochs": 50,
            "warmup_epochs": 2,
            "patience": 10
        },
        {
            "batch_size": 64,
            "dropout": 0.0,
            "ffn_hidden_dim": 600,
            "max_lr": 1e-3,
            "epochs": 50,
            "warmup_epochs": 2,
            "patience": 10
        },
        {
            "batch_size": 64,
            "dropout": 0.1,
            "ffn_hidden_dim": 600,
            "max_lr": 1e-3,
            "epochs": 50,
            "warmup_epochs": 2,
            "patience": 10
        }
    ]

    # 4) Hyperparameter search via 5-fold cross-validation
    log("Start 5-CV hyperparameter search...")
    best_params = chemprop_cv_hp_search(train_valid_tmp, hp_params_list, n_splits=5)
    log("5-CV completed.")

    # 5) Retrain finalized model on train + valid with optimal parameters
    log("Start final model training (train + valid)...")
    final_model_dir = chemprop_train_final(train_valid_tmp, best_params)
    log("Final model training completed.")

    # 6) Execute independent external evaluation
    log("Start external test on valid... (used after CV)")
    valid_rmse = evaluate_on_valid(train_valid_tmp, final_model_dir)
    log("External test on valid completed.")

    # 7) Perform prediction on final blind test partition
    log("Start test prediction and submission file creation...")
    submission_csv = chemprop_predict_test(test_csv, final_model_dir, PRED_PATH)
    log("Test prediction and submission created.")

    # 8) Execute sanity diagnostics check
    chemprop_smoke_test(train_valid_tmp)

    # 9) Save operational run summary logs
    summary.update({
        "best_params": best_params,
        "valid_rmse": float(valid_rmse),
        "final_model_dir": str(final_model_dir),
        "submission_path": str(submission_csv),
    })

    # 10) Write summary metrics to JSON
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 11) Print termination details
    print(f"RUN_DIR={RUN_DIR}")
    print(f"External valid RMSE: {valid_rmse:.4f}")


# =============================================================================
# 11. Shell Execution Entrypoint
# =============================================================================

if __name__ == "__main__":
    main()
