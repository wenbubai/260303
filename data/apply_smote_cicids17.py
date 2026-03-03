# magneto_torch/data/apply_smote_cicids17.py
import os
import json
import argparse
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np_dir", type=str, required=True,
                    help="e.g. magneto_torch/artifacts/cicids17_np")
    ap.add_argument("--out_dir", type=str, required=True,
                    help="e.g. magneto_torch/artifacts/cicids17_np_smote")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k_neighbors", type=int, default=5,
                    help="SMOTE k_neighbors; will be auto-clipped to minority_count-1")
    ap.add_argument("--sampling_strategy", type=str, default="auto",
                    help="SMOTE sampling_strategy, e.g. auto / 0.5 / 1.0")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Lazy import so user gets a clear error if not installed
    try:
        from imblearn.over_sampling import SMOTE
    except Exception as e:
        raise RuntimeError(
            "imbalanced-learn not installed. Run: pip install -U imbalanced-learn"
        ) from e

    # Load original arrays
    X_train = np.load(os.path.join(args.np_dir, "X_train.npy"))
    y_train = np.load(os.path.join(args.np_dir, "y_train.npy")).astype(np.int64)

    # Also copy test set (unchanged)
    X_test  = np.load(os.path.join(args.np_dir, "X_test.npy"))
    y_test  = np.load(os.path.join(args.np_dir, "y_test.npy")).astype(np.int64)

    # Basic stats
    classes, counts = np.unique(y_train, return_counts=True)
    cls_cnt = dict(zip(classes.tolist(), counts.tolist()))

    if len(classes) != 2:
        raise ValueError(f"Expected binary labels for CICIDS17 in this pipeline, got classes={classes}")

    # Determine minority class and safe k_neighbors
    minority_class = classes[np.argmin(counts)]
    minority_count = int(np.min(counts))
    k = min(int(args.k_neighbors), max(1, minority_count - 1))

    print("Train before SMOTE:", X_train.shape, "label counts:", cls_cnt,
          "minority_class:", int(minority_class), "minority_count:", minority_count,
          "k_neighbors_used:", k)

    smote = SMOTE(
        sampling_strategy=args.sampling_strategy,
        random_state=args.seed,
        k_neighbors=k
    )

    X_res, y_res = smote.fit_resample(X_train, y_train)

    classes2, counts2 = np.unique(y_res, return_counts=True)
    cls_cnt2 = dict(zip(classes2.tolist(), counts2.tolist()))
    print("Train after  SMOTE:", X_res.shape, "label counts:", cls_cnt2)

    # Save outputs
    np.save(os.path.join(args.out_dir, "X_train.npy"), X_res.astype(np.float32))
    np.save(os.path.join(args.out_dir, "y_train.npy"), y_res.astype(np.int64))
    np.save(os.path.join(args.out_dir, "X_test.npy"),  X_test.astype(np.float32))
    np.save(os.path.join(args.out_dir, "y_test.npy"),  y_test.astype(np.int64))

    # Copy optional files if exist (scaler/meta/idx) for bookkeeping
    for fn in ["meta.json", "scaler.pkl", "train_idx.npy", "test_idx.npy"]:
        src = os.path.join(args.np_dir, fn)
        if os.path.exists(src):
            dst = os.path.join(args.out_dir, fn)
            # binary copy for pkl/npy/json
            with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
                fdst.write(fsrc.read())

    # Write SMOTE meta
    meta = {
        "method": "SMOTE",
        "seed": args.seed,
        "k_neighbors_requested": int(args.k_neighbors),
        "k_neighbors_used": int(k),
        "sampling_strategy": args.sampling_strategy,
        "train_before": {"n": int(X_train.shape[0]), "counts": cls_cnt},
        "train_after":  {"n": int(X_res.shape[0]), "counts": cls_cnt2},
        "note": "SMOTE applied on tabular features (76-d). Test set unchanged."
    }
    with open(os.path.join(args.out_dir, "meta_smote.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Saved SMOTE np_dir:", args.out_dir)

if __name__ == "__main__":
    main()
