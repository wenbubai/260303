# magneto_torch/data/build_cicids17.py
import os, glob, argparse, json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler
import joblib

DROP_COLS_CANDIDATES = {
    # 强标签泄漏 / 非行为特征
    "Destination Port",

    # CICFlowMeter 可能的冗余列
    "Fwd Header Length.1",

    # 如果将来你的 CSV 里出现这些，也一并删（防御性）
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Dst Port",
    "Timestamp",
}


def read_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    # 标准化列名（去掉前后空格）
    df.columns = [c.strip() for c in df.columns]

    # 丢弃明显无用/泄漏字段（如果不存在不会报错）
    drop_cols = [c for c in df.columns if c in DROP_COLS_CANDIDATES]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Label 必须存在
    if "Label" not in df.columns:
        raise ValueError(f"[{csv_path}] missing 'Label' column. Found tail cols: {df.columns[-5:]}")

    # 二分类：BENIGN=0，其它=1
    y = (df["Label"].astype(str).str.strip().values != "BENIGN").astype(np.int64)
    df = df.drop(columns=["Label"])

    # 强制数值化：非数值转 NaN
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 处理 inf / -inf
    df = df.replace([np.inf, -np.inf], np.nan)

    # 先不填充：把 y 暂存到 df 里，便于整体处理缺失
    df["_y"] = y
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_n", type=int, default=100_000)
    ap.add_argument("--test_n", type=int, default=900_000)
    ap.add_argument("--normal_ratio", type=float, default=0.8)  # 训练/测试都按 80/20
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No csv found in {args.data_dir}")

    parts = []
    for p in csvs:
        print("Reading:", p)
        parts.append(read_and_clean(p))
    df = pd.concat(parts, axis=0, ignore_index=True)
    print("Merged shape:", df.shape)

    # 丢弃缺失过多的行：只要有 NaN 就删（最严格，先保证跑通）
    # 之后你也可以改为用中位数填充以保留更多样本。
    before = len(df)
    df = df.dropna(axis=0)
    after = len(df)
    print(f"Drop NaN rows: {before-after} removed, remain {after}")

    y = df["_y"].astype(np.int64).values
    X = df.drop(columns=["_y"]).astype(np.float32).values
    print("X shape:", X.shape, "y ratio attack:", y.mean())

    # 目标：训练集 100k (80/20), 测试集 900k (80/20)
    # 做法：分别在 normal/attack 内抽样，再拼起来（最可控，避免总体分层不够样本）
    rng = np.random.default_rng(args.seed)
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    rng.shuffle(idx0); rng.shuffle(idx1)

    train_n0 = int(args.train_n * args.normal_ratio)
    train_n1 = args.train_n - train_n0
    test_n0 = int(args.test_n * args.normal_ratio)
    test_n1 = args.test_n - test_n0

    assert train_n0 <= len(idx0) and test_n0 <= (len(idx0) - train_n0), "Not enough BENIGN samples"
    assert train_n1 <= len(idx1) and test_n1 <= (len(idx1) - train_n1), "Not enough ATTACK samples"

    train_idx = np.concatenate([idx0[:train_n0], idx1[:train_n1]])
    test_idx  = np.concatenate([idx0[train_n0:train_n0+test_n0], idx1[train_n1:train_n1+test_n1]])
    rng.shuffle(train_idx); rng.shuffle(test_idx)

    # scaler 只用训练集拟合
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])

    # 保存
    np.save(os.path.join(args.out_dir, "train_idx.npy"), train_idx)
    np.save(os.path.join(args.out_dir, "test_idx.npy"), test_idx)
    joblib.dump(scaler, os.path.join(args.out_dir, "scaler.pkl"))

    # 为后续编码保存 numpy（避免重复读 CSV）
    np.save(os.path.join(args.out_dir, "X_train.npy"), X_train.astype(np.float32))
    np.save(os.path.join(args.out_dir, "y_train.npy"), y[train_idx].astype(np.int64))
    np.save(os.path.join(args.out_dir, "X_test.npy"), X_test.astype(np.float32))
    np.save(os.path.join(args.out_dir, "y_test.npy"), y[test_idx].astype(np.int64))

    meta = {
        "csvs": csvs,
        "X_dim": int(X.shape[1]),
        "train": {"n": int(len(train_idx)), "benign": int(train_n0), "attack": int(train_n1)},
        "test": {"n": int(len(test_idx)), "benign": int(test_n0), "attack": int(test_n1)},
        "seed": int(args.seed),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("Done. Meta:", meta)

if __name__ == "__main__":
    main()
