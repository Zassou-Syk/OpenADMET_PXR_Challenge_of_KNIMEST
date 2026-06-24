#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================================
# CheMeleon (Chemprop v2) FFN Embedding Extraction Workflow
#
# ACADEMIC & REPRESENTATIVE REFERENCE USE ONLY
#
# IMPORTANT NOTICE & DISCLAIMER:
# This script serves as a conceptual, representative sample to demonstrate 
# the structural workflow of extracting latent layer embeddings (FFN block indices) 
# from deep message-passing neural network (D-MPNN) models. To execute this 
# script successfully, you must customize the directory paths, model checkpoint 
# paths, and batching constraints to conform to your local file system structure 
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

from pathlib import Path
import subprocess
import pandas as pd
import glob
import sys
import shutil

# =============================================================================
# 1. Path Settings (please customize to conform to your environment)
# =============================================================================
# Local project root directory (e.g., Path(".") or specific absolute paths)
BASE_DIR = Path(".")

# Output directory for extracted features
DESCRIPTOR_DIR = BASE_DIR / "data" / "processed"
DESCRIPTOR_DIR.mkdir(parents=True, exist_ok=True)

# Locations of pre-trained Chemprop models and intermediate SMILES CSV files
MODEL_DIR = BASE_DIR / "models" / "chemprop_model"
TRAIN_SMILES_PATH = BASE_DIR / "data" / "processed" / "train_valid_val.csv"
TEST_SMILES_PATH  = BASE_DIR / "data" / "processed" / "test.csv"

MODEL_PATH = MODEL_DIR / "best.pt"

# Chunk size (for batch-wise splitting) and padding length (aligned with Chemprop's internal batch_size)
CHUNK_SIZE = 64
PAD_TO = 64

# Temporary directory for chunk storage
TMP_DIR = DESCRIPTOR_DIR / "tmp_chunks"
if TMP_DIR.exists():
    shutil.rmtree(TMP_DIR)
TMP_DIR.mkdir(parents=True, exist_ok=True)

def pad_chunk_to(chunk_df: pd.DataFrame, pad_to: int) -> (pd.DataFrame, int):
    """
    Pads the chunk_df to have at least `pad_to` rows by replicating the last row.
    Returns: (padded_df, original_n)
    """
    original_n = len(chunk_df)
    if original_n == 0:
        return chunk_df, 0
    if original_n >= pad_to:
        return chunk_df.reset_index(drop=True), original_n
    # Replicate the last row to achieve the pad_to count
    last_row = chunk_df.iloc[[-1]]
    n_pad = pad_to - original_n
    pad_df = pd.concat([chunk_df, pd.concat([last_row]*n_pad, ignore_index=True)], ignore_index=True)
    return pad_df.reset_index(drop=True), original_n

def run_chemprop_on_chunks(input_csv: Path, prefix_outname: str):
    """
    Splits input_csv into subsets of size CHUNK_SIZE, and executes chemprop fingerprint extraction for each.
    Sub-sized chunks are padded to PAD_TO beforehand, and only the first original_n rows of output are retrieved.
    Returns a unified DataFrame matching the exact row count of the input.
    """
    df = pd.read_csv(input_csv)
    n = len(df)
    if n == 0:
        return pd.DataFrame()

    chunk_outputs = []
    chunk_files = []

    # Split into chunk files
    for i in range(0, n, CHUNK_SIZE):
        chunk_df = df.iloc[i:i+CHUNK_SIZE].reset_index(drop=True)
        chunk_path = TMP_DIR / f"{prefix_outname}_chunk_{i//CHUNK_SIZE}.csv"
        chunk_df.to_csv(chunk_path, index=False)
        chunk_files.append(chunk_path)

    # Run chemprop on each chunk with padding handling
    for idx, chunk_path in enumerate(chunk_files):
        chunk_df = pd.read_csv(chunk_path)
        padded_df, original_n = pad_chunk_to(chunk_df, PAD_TO)

        # Temporary padded file
        padded_path = TMP_DIR / f"{prefix_outname}_chunk_{idx}_padded.csv"
        padded_df.to_csv(padded_path, index=False)

        out_base = TMP_DIR / f"{prefix_outname}_chunk_{idx}_out.csv"
        cmd = [
            "chemprop", "fingerprint",
            "-i", str(padded_path),
            "--model-paths", str(MODEL_PATH),
            "-o", str(out_base),
            "--ffn-block-index", "1",
        ]
        print(f"Running chemprop on chunk {idx}: {cmd}")
        subprocess.run(cmd, check=True)

        # Detect outputs with glob as Chemprop may save under names like out_base_0.csv
        matched = sorted(glob.glob(str(TMP_DIR / f"{prefix_outname}_chunk_{idx}_out*.csv")))
        if not matched:
            raise FileNotFoundError(f"chemprop output not found for chunk {idx}")
        out_path = Path(matched[0])
        print(f"Detected chemprop output: {out_path}")

        out_df = pd.read_csv(out_path)
        # Revert padding by slicing original row counts
        if original_n > 0:
            out_df = out_df.iloc[:original_n].reset_index(drop=True)
        else:
            out_df = out_df.reset_index(drop=True)

        chunk_outputs.append(out_df)

    # Concatenate chunk outputs while preserving original row order
    if chunk_outputs:
        combined_fp = pd.concat(chunk_outputs, axis=0, ignore_index=True)
    else:
        combined_fp = pd.DataFrame()

    # Validate output length integrity
    if len(combined_fp) != n:
        raise RuntimeError(f"Combined fingerprint rows ({len(combined_fp)}) != input rows ({n}).")

    return combined_fp

def safe_select_columns(df: pd.DataFrame, cols):
    out = {}
    for c in cols:
        if c in df.columns:
            out[c] = df[c]
        else:
            out[c] = pd.Series([pd.NA] * len(df), index=df.index)
    return pd.DataFrame(out)

# ---- Pipeline Execution ----
print("Model path:", MODEL_PATH)
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not TRAIN_SMILES_PATH.exists():
    raise FileNotFoundError(f"Train SMILES not found: {TRAIN_SMILES_PATH}")
if not TEST_SMILES_PATH.exists():
    raise FileNotFoundError(f"Test SMILES not found: {TEST_SMILES_PATH}")

# Train partition feature extraction
print("=== Starting chunked embedding extraction for training set ===")
train_fp_df = run_chemprop_on_chunks(TRAIN_SMILES_PATH, "train")
train_smiles_df = pd.read_csv(TRAIN_SMILES_PATH)
prefix_train = safe_select_columns(train_smiles_df, ["id", "smiles", "target"])
merged_train = pd.concat([prefix_train.reset_index(drop=True), train_fp_df.reset_index(drop=True)], axis=1)
final_train_path = DESCRIPTOR_DIR / "train_fp_0.csv"
merged_train.to_csv(final_train_path, index=False)
print(f"Saved: {final_train_path} (rows={len(merged_train)})")

# Test partition feature extraction
print("=== Starting chunked embedding extraction for testing set ===")
test_fp_df = run_chemprop_on_chunks(TEST_SMILES_PATH, "test")
test_smiles_df = pd.read_csv(TEST_SMILES_PATH)
prefix_test = safe_select_columns(test_smiles_df, ["id", "smiles", "target"])
merged_test = pd.concat([prefix_test.reset_index(drop=True), test_fp_df.reset_index(drop=True)], axis=1)
final_test_path = DESCRIPTOR_DIR / "test_fp_0.csv"
merged_test.to_csv(final_test_path, index=False)
print(f"Saved: {final_test_path} (rows={len(merged_test)})")

# Remove intermediate chunk directories
shutil.rmtree(TMP_DIR)
print("Temporary chunk files removed.")
print("Pipeline execution complete.")
