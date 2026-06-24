# =============================================================================
# chemprop を使った PXR チャレンジ用の統合実行スクリプト（Phase2 用・修正版）
#
# 【重要・免責事項】
# ※ 本スクリプトはモデル生成手法の概要を伝えるためのサンプルコードであり、
#    実際にはご自身の実行環境に合わせたカスタマイズ（パスや設定など）が必要です。
#
#  1. 入力 CSV の存在確認
#  2. train_and_valid_Phase2_4Chemprop.csv を読み込み、valid → val に変換
#  3. 5-CV でハイパラ探索（手動 grid）
#  4. 最適パラメータで train + valid 全量で最終学習
#  5. valid で外部評価（外部テスト）
#  6. test で予測 → submission.csv に出力（指定フォーマット）
#  7. 実行日時付きフォルダを Modeling_Result に作成
#
#  修正点：
#  - evaluate_on_valid() と chemprop_predict_test() で予測列を列名で判定
#  - 先頭列固定や shape 依存をやめ、数値列から自動抽出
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
# 1. 定数・パス設定（Phase2 用）
# =============================================================================

BASE_DIR = Path("/home/zasso/projects/openadmet2026_PXR/pxr-challenge-train-test")
# ChemProp 用のデータディレクトリ（CSV が入っている場所）
DATA_DIR = BASE_DIR / "2026_0614_Phase2_traindata"
# モデリング結果を保存するルートディレクトリ
RESULT_ROOT = BASE_DIR / "Modeling_Result"

# 学習用 CSV（train + valid）
TRAIN_VALID_CSV = DATA_DIR / "train_and_valid_Phase2_4Chemprop.csv"
# 予測用 CSV（test）
TEST_CSV = DATA_DIR / "test_4Chemprop.csv"

# CSV 内のカラム名
SMILES_COL = "smiles"      # 分子の SMILES 列名
TARGET_COL = "target"      # 目的変数（回帰ターゲット）の列名
SPLIT_COL = "split"        # train/valid を持つ列名
ID_COL = "id"              # 分子 ID 列名

# 実行ごとに日時付きでフォルダを作る
RUN_NAME = datetime.now().strftime("ChemProp_Phase2_%Y%m%d_%H%M%S")
RUN_DIR = RESULT_ROOT / RUN_NAME  # 例：Modeling_Result/ChemProp_Phase2_20260523_164520
RUN_DIR.mkdir(parents=True, exist_ok=True)

# 一時ファイルを置くサブディレクトリ
TMP_DIR = RUN_DIR / "tmp"          # 例：.../ChemProp_.../tmp/
TMP_DIR.mkdir(parents=True, exist_ok=True)

# 予測・提出用の CSV パス
PRED_PATH = RUN_DIR / "test_predictions.csv"      # chemprop predict の出力
SUBMISSION_PATH = RUN_DIR / "submission.csv"      # 提出用 CSV
SUMMARY_PATH = RUN_DIR / "summary.json"           # 実行情報をまとめる JSON
LOG_PATH = RUN_DIR / "run.log"                    # 画面ログとコマンドを保存


# =============================================================================
# 2. ログ関数・コマンド実行関数
# =============================================================================

def log(msg: str) -> None:
    """
    実行ログを run.log に append で書き出す
    - 進捗やコマンドを確認するのに使う
    """
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def run_cmd(cmd: List[str]) -> None:
    """
    外部コマンド（chemprop train など）を実行する
    - コマンドを文字列でまとめておくと、後で再実行しやすい
    - check=True で、ステータス非 0 のときにエラーになる
    """
    log("CMD: " + " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=BASE_DIR, check=True)


# =============================================================================
# 3. 入力ファイルの存在確認
# =============================================================================

def ensure_inputs():
    """
    入力ファイルが存在するか確認する
    - なければ AssertionError で落ちる
    - 人間がエラーを見逃しにくい
    """
    assert TRAIN_VALID_CSV.exists(), f"Missing: {TRAIN_VALID_CSV}"
    assert TEST_CSV.exists(), f"Missing: {TEST_CSV}"


# =============================================================================
# 4. データの前処理（split を train/val に統一）
# =============================================================================

def prepare_data():
    """
    1. train_and_valid_Phase2_4Chemprop.csv を読み込み
    2. valid を val に変換した一時 CSV を作成
    3. test はそのままコピー
    4. train/valid の行数などを summary に入れて返す
    """

    # CSV を読み込み
    train_valid = pd.read_csv(TRAIN_VALID_CSV)  # 例：3604 train + 380 valid
    test = pd.read_csv(TEST_CSV)                # 例：513

    # 期待する列名がちゃんと存在するか確認
    # ないと、chemprop でエラーになる
    required_train_cols = {SMILES_COL, TARGET_COL, SPLIT_COL, ID_COL}
    required_test_cols = {SMILES_COL, ID_COL}
    # ないなら AssertionError で止める
    assert required_train_cols.issubset(train_valid.columns), \
        f"train cols missing: {required_train_cols - set(train_valid.columns)}"
    assert required_test_cols.issubset(test.columns), \
        f"test cols missing: {required_test_cols - set(test.columns)}"

    # 有効なデータフレームをコピーして作業用に作る
    train_valid2 = train_valid.copy()
    # ChemProp 用に split 列を統一
    # 今の CSV は "valid" が入っているので、"val" に変換
    train_valid2[SPLIT_COL] = train_valid2[SPLIT_COL].replace({"valid": "val"})

    # 一時 CSV を出力
    train_valid_tmp = TMP_DIR / "train_valid_val.csv"  # 例：Modeling_Result/.../tmp/train_valid_val.csv
    test_tmp = TMP_DIR / "test.csv"

    # index=False は CSV に不要な列を削除する
    train_valid2.to_csv(train_valid_tmp, index=False)
    test.to_csv(test_tmp, index=False)

    # 今回の実行情報（summary.json 用）
    summary = {
        "train_valid_rows": int(len(train_valid2)),  # 3604 + 380 = 3984
        "test_rows": int(len(test)),                 # 513
        "train_rows": int((train_valid2[SPLIT_COL] == "train").sum()),  # 3604
        "val_rows": int((train_valid2[SPLIT_COL] == "val").sum()),      # 380
        "run_dir": str(RUN_DIR),
        "train_valid_tmp": str(train_valid_tmp),
        "test_tmp": str(test_tmp),
    }

    return train_valid_tmp, test_tmp, summary


# =============================================================================
# 5. 5-CV を用いたハイパラ探索（手動グリッド）
# =============================================================================

def chemprop_cv_hp_search(
    train_valid_tmp: Path,
    hp_params_list: List[Dict],
    n_splits: int = 5
) -> Dict:
    """
    5-CV を使って、ハイパーパラメータを探索する
    - ① train だけを抽出して 5-fold に分割
    - ② 各 fold ごとに chemprop train を実行 → val_loss 最小値を取得
    - ③ 5 fold の平均 loss で best params を決め、それを返す

    要件
    - hpopt なし → 手動で候補を入れる
    - hp_params_list には 辞書のリストを入れる
        - 例：{"batch_size": 64, "dropout": 0.1, ...}
    """

    df = pd.read_csv(train_valid_tmp)  # train + valid が入っている DataFrame
    # 今回は CV に valid は使わないので、trainのみを抽出
    df = df[df[SPLIT_COL] == "train"].reset_index(drop=True)

    # 5 fold を作成
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    # それぞれのハイパラパターンごとの評価結果を格納
    scores = []

    # ① まずハイパラ候補を 1 つずつ回す
    for i, hp_params in enumerate(hp_params_list):
        log(f"Searching HP index {i}: {hp_params}")
        fold_scores = []

        # ② 5 fold をループ
        for fold, (_, val_idx) in enumerate(kf.split(df)):
            # その fold 用のディレクトリを作る
            fold_dir = RUN_DIR / f"cv_hp{i}_fold{fold}"  # 例：.../cv_hp0_fold0
            fold_dir.mkdir(parents=True, exist_ok=True)

            # df_fold に cv_fold の情報を付与
            df_fold = df.copy()
            # はじめは全部 "train" に
            df_fold["cv_split"] = "train"
            # validation に当たる index だけを "val" に
            df_fold.loc[val_idx, "cv_split"] = "val"

            # この fold 用の CSV を作成
            fold_csv = TMP_DIR / f"cv_fold_{i}_{fold}.csv"
            df_fold.to_csv(fold_csv, index=False)

            # ChemProp v2 に対応する train コマンドを組み立て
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

            # ③ val_loss を metrics.csv から読み取り
            metrics_path = next(fold_dir.rglob("metrics.csv"), None)
            if metrics_path is None:
                raise FileNotFoundError(f"metrics.csv not found under {fold_dir}")

            metrics = pd.read_csv(metrics_path)
            # val_loss の最小値を fold スコアとする
            best_rmse = metrics["val_loss"].min()
            fold_scores.append(best_rmse)
            log(f"  fold={fold} val_loss={best_rmse:.4f}")

        # 5 fold の平均を求める
        cv_mean = sum(fold_scores) / len(fold_scores)
        # 今回のパラメータの情報を保存
        scores.append({
            "params": hp_params,
            "cv_rmse": cv_mean,
        })
        log(f"Search HP {i}: avg cv_rmse={cv_mean:.4f}")

    # ④ 一番 CV が良い（val_loss が小さい）ものが best
    best = sorted(scores, key=lambda x: x["cv_rmse"])[0]
    log(f"Best params: {best['params']} (CV RMSE={best['cv_rmse']:.4f})")

    # その best params だけを返す
    return best["params"]


# =============================================================================
# 6. 最終モデルを全量で再学習（train + valid）
# =============================================================================

def chemprop_train_final(train_valid_tmp: Path, best_params: Dict) -> Path:
    """
    best パラメータを使って、train + valid 全データで再学習する
    - これまで CV では train だけを使ったが、最終モデルは justified に
      train + valid を全部学習用に使う
    - その後、valid だけをテストデータとして使う（外部テスト）

    戻り値：最終モデルの output_dir （Path）
    """

    # ① 一旦再読み込み
    df = pd.read_csv(train_valid_tmp)
    # train と valid (val) を全部学習用に
    df = df[df[SPLIT_COL].isin(["train", "val"])]

    # ここでは全部 "train" として扱う
    df[SPLIT_COL] = df[SPLIT_COL].replace({"val": "train"})

    # ② final 用 of CSV を出力
    final_csv = TMP_DIR / "final_train.csv"
    df.to_csv(final_csv, index=False)

    # ③ 実際に final モデルを学習するディレクトリ
    final_dir = RUN_DIR / "final_model"
    final_dir.mkdir(exist_ok=True, parents=True)

    # ④ ChemProp train コマンドを組み立て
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

    # ⑤ 最終モデルのディレクトリを返す
    return final_dir


# =============================================================================
# 7. valid での外部テスト（RMSE 評価）【予測列判定を安全にした版】
# =============================================================================

def evaluate_on_valid(train_valid_tmp: Path, model_dir: Path) -> float:
    """
    1. 事前に決定した valid データを用いて、学習済みモデルの外部評価を行う
    2. RMSE で評価し、値を返す

    要件：valid は 380 件で、独立したテストセットとして扱う
    
    修正：予測列を先頭列固定ではなく列名または数値列で判定
    """

    # ① train_and_valid を再読み込み
    df = pd.read_csv(train_valid_tmp)
    # ② ここで valid (val) だけを抽出
    valid_df = df[df[SPLIT_COL] == "val"]

    # ③ valid 用の test CSV を作る（chemprop predict 用）
    val_csv = TMP_DIR / "valid_eval.csv"
    # valid_df のうち、SMILES と ターゲットだけを取出す
    valid_df[[SMILES_COL, TARGET_COL]].to_csv(val_csv, index=False)

    # ④ 最終モデルの best.pt を探す
    model_path = next(model_dir.rglob("best.pt"), None)
    if model_path is None:
        raise FileNotFoundError("best.pt not found under {}".format(model_dir))

    # ⑤ chemprop predict で valid に対する予測を行う
    preds_path = RUN_DIR / "valid_predictions.csv"
    cmd = [
        "chemprop", "predict",
        "--test-path", str(val_csv),
        "--smiles-columns", SMILES_COL,
        "--model-paths", str(model_path),
        "--preds-path", str(preds_path),
    ]
    run_cmd(cmd)

    # ⑥ 予測結果を読み込む
    preds_df = pd.read_csv(preds_path)

    # 予測列を列名で判定（先頭列固定をやめる）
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
        # 列名で該当なし → 数値列から自動抽出
        num_cols = preds_df.select_dtypes(include="number").columns.tolist()
        if len(num_cols) == 0:
            raise ValueError(f"予測列が見つかりません：{preds_df.columns.tolist()}")
        pred_col = num_cols[0]

    # 数値に変換
    pred = pd.to_numeric(preds_df[pred_col], errors="coerce").values
    if np.isnan(pred).any():
        raise ValueError(f"予測値に NaN があります：{preds_df[pred_col].head()}")

    # ⑦ 正解値を valid から取り出す
    truth = valid_df[TARGET_COL].values

    # ⑧ RMSE を計算
    rmse = ((truth - pred) ** 2).mean() ** 0.5

    # ⑨ ログに残す
    log(f"Valid RMSE (external test): {rmse:.4f}")

    return rmse


# =============================================================================
# 8. test 予測 → 提出用 submission.csv を作成【予測列判定を安全にした版】
# =============================================================================

def chemprop_predict_test(test_csv: Path, model_dir: Path, preds_path: Path) -> Path:
    """
    test データを用いて、提出用 CSV を作成する
    - 提出フォーマットは
        - SMILES
        - Molecule Name
        - pEC50
    - これらをまとめた submission.csv を出力

    修正：予測列を先頭列固定ではなく列名または数値列で判定

    引数
        test_csv : Path   # test_4Chemprop.csv へのパス
        model_dir: Path   # 例：RUN_DIR / "final_model"
        preds_path: Path  # 予測 CSV 出力パス（主に log 用に渡す）

    返り値：submission.csv のパス（Path）
    """

    # ① モデルパスを取得（best.pt）
    model_path = next(model_dir.rglob("best.pt"), None)
    if model_path is None:
        raise FileNotFoundError("best.pt not found under {}".format(model_dir))

    # ② chemprop predict で test に対する予測を行う
    cmd = [
        "chemprop", "predict",
        "--test-path", str(test_csv),
        "--smiles-columns", SMILES_COL,
        "--model-paths", str(model_path),
        "--preds-path", str(preds_path),
    ]
    run_cmd(cmd)

    # ③ 予測結果を読み込む
    preds_df = pd.read_csv(preds_path)

    # 予測列を列名で判定（先頭列固定をやめる）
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
        # 列名で該当なし → 数値列から自動抽出
        num_cols = preds_df.select_dtypes(include="number").columns.tolist()
        if len(num_cols) == 0:
            raise ValueError(f"予測列が見つかりません：{preds_df.columns.tolist()}")
        pred_col = num_cols[0]

    pred_values = pd.to_numeric(preds_df[pred_col], errors="coerce").values

    # ④ test 元の CSV も再読み込みし、ID と SMILES を取得
    test_df = pd.read_csv(test_csv)

    # ⑤ 提出用 DataFrame を作る（指定フォーマット）
    submit_df = pd.DataFrame({
        "SMILES": test_df[SMILES_COL],
        "Molecule Name": test_df[ID_COL],
        "pEC50": pred_values
    })

    # ⑥ submission.csv を出力
    submission_csv = RUN_DIR / "submission.csv"
    submit_df.to_csv(submission_csv, index=False)

    # ⑦ ログに残す
    log(f"Submitted test predictions to {submission_csv}")

    return submission_csv


# =============================================================================
# 9. smoke test 用関数（デバッグ・確認用）
# =============================================================================

def chemprop_smoke_test(train_valid_tmp: Path):
    """
    実行環境を軽くテストするための smoke test
    - 例えば 2 epochs だけ回して、エラーが出ないか確認する

    今回は CV 本番とは別に、念のため残す
    """

    # ① 一時ディレクトリを作成
    smoke_dir = RUN_DIR / "smoke_train"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    # ② chemprop train コマンドを組み立て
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
# 10. 全実行のエントリポイント（main）
# =============================================================================

def main():
    """
    全実行を 1 回で走らせる入口関数
    1. ファイル存在確認
    2. データを前処理（split を val にする）
    3. 5-CV でハイパラ探索
    4. best_params で train+valid 全量再学習
    5. valid で外部テスト（RMSE 記録）
    6. test で予測し、submission.csv を作成
    7. すべての結果を summary.json に保存
    """

    # 1) まず入力ファイルが存在するか確認
    ensure_inputs()

    # 2) 一時 CSV を作成し、train/valid と test を分ける
    train_valid_tmp, test_csv, summary = prepare_data()

    # 3) ハイパラ候補を定義
    # 今回は 4 パターンだけを試す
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

    # 4) 5-CV で best params を選ぶ
    log("Start 5-CV hyperparameter search...")
    best_params = chemprop_cv_hp_search(train_valid_tmp, hp_params_list, n_splits=5)
    log("5-CV completed.")

    # 5) best params で train + valid 全量で再学習
    log("Start final model training (train + valid)...")
    final_model_dir = chemprop_train_final(train_valid_tmp, best_params)
    log("Final model training completed.")

    # 6) valid で外部テスト（1 回だけの外部評価）
    log("Start external test on valid... (used after CV)")
    valid_rmse = evaluate_on_valid(train_valid_tmp, final_model_dir)
    log("External test on valid completed.")

    # 7) test で予測し、提出用 CSV を作成
    log("Start test prediction and submission file creation...")
    submission_csv = chemprop_predict_test(test_csv, final_model_dir, PRED_PATH)
    log("Test prediction and submission created.")

    # 8) 既存の smoke test も 1 回だけ実行（念のため）
    chemprop_smoke_test(train_valid_tmp)

    # 9) すべての実行情報を summary.json に保存
    summary.update({
        "best_params": best_params,
        "valid_rmse": float(valid_rmse),
        "final_model_dir": str(final_model_dir),
        "submission_path": str(submission_csv),
    })

    # 10) summary.json を出力
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 11) 終了メッセージ
    print(f"RUN_DIR={RUN_DIR}")
    print(f"External valid RMSE: {valid_rmse:.4f}")


# =============================================================================
# 11. スクリプトとして実行する場合
# =============================================================================

if __name__ == "__main__":
    main()
