#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================================
# CheMeleon (Chemprop v2) FFN Embeddings 特徴量抽出スクリプト
#
# 【重要・免責事項】
# ※ 本スクリプトは特徴量抽出手法の概要を伝えるためのサンプルコードであり、
#    実際にはご自身の実行環境に合わせたカスタマイズ（パスや設定など）が必要です。
# =============================================================================

from pathlib import Path
import subprocess
import pandas as pd
import glob
import sys
import shutil

# =============================================================================
# 1. パス設定（実行環境に合わせて適宜書き換えてください）
# =============================================================================
# ローカルプロジェクトのベースディレクトリ（例: Path(".") または特定の絶対パス）
BASE_DIR = Path(".")

# 抽出した特徴量の出力先フォルダ
DESCRIPTOR_DIR = BASE_DIR / "data" / "processed"
DESCRIPTOR_DIR.mkdir(parents=True, exist_ok=True)

# 学習済みのChemPropモデルおよび中間データ（SMILES CSV）の格納場所
MODEL_DIR = BASE_DIR / "models" / "chemprop_model"
TRAIN_SMILES_PATH = BASE_DIR / "data" / "processed" / "train_valid_val.csv"
TEST_SMILES_PATH  = BASE_DIR / "data" / "processed" / "test.csv"

MODEL_PATH = MODEL_DIR / "best.pt"

# チャンクサイズ（分割単位）とパディング長（ChemProp の内部 batch_size に合わせる）
CHUNK_SIZE = 64
PAD_TO = 64  # ChemProp の内部 batch_size に合わせる（ログで 64 が出ているなら 64）

# 一時チャンク保存ディレクトリ
TMP_DIR = DESCRIPTOR_DIR / "tmp_chunks"
if TMP_DIR.exists():
    shutil.rmtree(TMP_DIR)
TMP_DIR.mkdir(parents=True, exist_ok=True)

def pad_chunk_to(chunk_df: pd.DataFrame, pad_to: int) -> (pd.DataFrame, int):
    """
    chunk_df を pad_to 行以上にするために最後の行を複製してパディングする。
    戻り値: (padded_df, original_n)
    """
    original_n = len(chunk_df)
    if original_n == 0:
        return chunk_df, 0
    if original_n >= pad_to:
        return chunk_df.reset_index(drop=True), original_n
    # 最後の行を複製して pad_to にする
    last_row = chunk_df.iloc[[-1]]
    n_pad = pad_to - original_n
    pad_df = pd.concat([chunk_df, pd.concat([last_row]*n_pad, ignore_index=True)], ignore_index=True)
    return pad_df.reset_index(drop=True), original_n

def run_chemprop_on_chunks(input_csv: Path, prefix_outname: str):
    """
    input_csv を CHUNK_SIZE ごとに分割し、各チャンクに対して chemprop fingerprint を実行。
    小さいチャンクは PAD_TO にパディングしてから実行し、出力の先頭 original_n 行だけを取り出して結合する。
    最終的に入力と同じ行数の DataFrame を返す。
    """
    df = pd.read_csv(input_csv)
    n = len(df)
    if n == 0:
        return pd.DataFrame()

    chunk_outputs = []
    chunk_files = []

    # 分割してチャンクファイルを作成
    for i in range(0, n, CHUNK_SIZE):
        chunk_df = df.iloc[i:i+CHUNK_SIZE].reset_index(drop=True)
        chunk_path = TMP_DIR / f"{prefix_outname}_chunk_{i//CHUNK_SIZE}.csv"
        chunk_df.to_csv(chunk_path, index=False)
        chunk_files.append(chunk_path)

    # 各チャンクに対して chemprop を実行（パディング対応）
    for idx, chunk_path in enumerate(chunk_files):
        chunk_df = pd.read_csv(chunk_path)
        padded_df, original_n = pad_chunk_to(chunk_df, PAD_TO)

        # 一時パディングファイル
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

        # chemprop は out_base_0.csv のような名前で保存することがあるため glob で検出
        matched = sorted(glob.glob(str(TMP_DIR / f"{prefix_outname}_chunk_{idx}_out*.csv")))
        if not matched:
            raise FileNotFoundError(f"chemprop output not found for chunk {idx}")
        out_path = Path(matched[0])
        print(f"Detected chemprop output: {out_path}")

        out_df = pd.read_csv(out_path)
        # パディングして処理した場合は元の行数だけ切り出す
        if original_n > 0:
            out_df = out_df.iloc[:original_n].reset_index(drop=True)
        else:
            out_df = out_df.reset_index(drop=True)

        chunk_outputs.append(out_df)

    # チャンク出力を順に結合（元の順序を保持）
    if chunk_outputs:
        combined_fp = pd.concat(chunk_outputs, axis=0, ignore_index=True)
    else:
        combined_fp = pd.DataFrame()

    # 最終的に行数が入力と一致することを確認（なければ例外）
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

# ---- 実行開始 ----
print("モデルパス:", MODEL_PATH)
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not TRAIN_SMILES_PATH.exists():
    raise FileNotFoundError(f"Train SMILES not found: {TRAIN_SMILES_PATH}")
if not TEST_SMILES_PATH.exists():
    raise FileNotFoundError(f"Test SMILES not found: {TEST_SMILES_PATH}")

# train
print("=== train をチャンク処理で実行 ===")
train_fp_df = run_chemprop_on_chunks(TRAIN_SMILES_PATH, "train")
train_smiles_df = pd.read_csv(TRAIN_SMILES_PATH)
prefix_train = safe_select_columns(train_smiles_df, ["id", "smiles", "target"])
merged_train = pd.concat([prefix_train.reset_index(drop=True), train_fp_df.reset_index(drop=True)], axis=1)
final_train_path = DESCRIPTOR_DIR / "train_fp_0.csv"
merged_train.to_csv(final_train_path, index=False)
print(f"Saved: {final_train_path} (rows={len(merged_train)})")

# test
print("=== test をチャンク処理で実行 ===")
test_fp_df = run_chemprop_on_chunks(TEST_SMILES_PATH, "test")
test_smiles_df = pd.read_csv(TEST_SMILES_PATH)
prefix_test = safe_select_columns(test_smiles_df, ["id", "smiles", "target"])
merged_test = pd.concat([prefix_test.reset_index(drop=True), test_fp_df.reset_index(drop=True)], axis=1)
final_test_path = DESCRIPTOR_DIR / "test_fp_0.csv"
merged_test.to_csv(final_test_path, index=False)
print(f"Saved: {final_test_path} (rows={len(merged_test)})")

# 一時ファイルを削除（必要なければコメントアウト）
shutil.rmtree(TMP_DIR)
print("Temporary chunk files removed.")
print("完了")
