# magneto_torch/encoding/fit_mapping.py
import os, json, argparse
import numpy as np
from sklearn.manifold import TSNE
from sklearn.feature_selection import mutual_info_classif

def rotate_to_min_bbox(points: np.ndarray) -> np.ndarray:
    """
    简化版：不做 convex hull + OBB 精确旋转（工程上可先省略）。
    先保证复现主流程：t-SNE -> 归一化 -> grid。
    若你后续要严格贴论文的 hull/rotation，我们再加进去。
    """
    return points

def scale_to_unit(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mn = points.min(axis=0)
    mx = points.max(axis=0)
    return (points - mn) / (mx - mn + eps)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np_dir", type=str, required=True,
                    help="目录：包含 X_train.npy, y_train.npy, scaler.pkl, meta.json")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--image_size", type=int, default=10)
    ap.add_argument("--tsne_perplexity", type=float, default=30.0)
    ap.add_argument("--tsne_lr", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    X_train = np.load(os.path.join(args.np_dir, "X_train.npy"))  # [N, M]
    y_train = np.load(os.path.join(args.np_dir, "y_train.npy"))  # [N]
    N, M = X_train.shape
    H = W = args.image_size

    # 1) 关键：t-SNE 是对“特征”做，而不是对“样本”做
    # T' : [M, N]
    X_feat = X_train.T  # [M, N]

    print(f"X_train: {X_train.shape}, X_feat(T'): {X_feat.shape}, image: {H}x{W}")

    # 2) t-SNE to 2D for each feature
    tsne = TSNE(
        n_components=2,
        perplexity=args.tsne_perplexity,
        learning_rate=args.tsne_lr,
        init="random",
        random_state=args.seed,
        n_iter=2000,
        verbose=1,
        method="barnes_hut",
    )
    coords = tsne.fit_transform(X_feat)  # [M, 2]

    # 3) 可选旋转（简化版先不做 OBB，保证流程跑通）
    coords = rotate_to_min_bbox(coords)

    # 4) 归一化到 [0,1]，再映射到 grid
    coords01 = scale_to_unit(coords)
    # 将坐标映射到像素索引（0..H-1, 0..W-1）
    # 注意：row 对应 y，col 对应 x
    cols = np.clip((coords01[:, 0] * (W - 1)).round().astype(int), 0, W - 1)
    rows = np.clip((coords01[:, 1] * (H - 1)).round().astype(int), 0, H - 1)

    # 5) 统计 collision：同一像素多个特征
    pixel_to_feats = {}
    for j in range(M):
        key = (int(rows[j]), int(cols[j]))
        pixel_to_feats.setdefault(key, []).append(j)

    collisions = {k: v for k, v in pixel_to_feats.items() if len(v) > 1}
    print(f"Total pixels used: {len(pixel_to_feats)}/{H*W}, collisions pixels: {len(collisions)}")

    # 6) MI 冲突处理：对每个 collision pixel，选 MI 最大的特征保留
    # mutual_info_classif 输入 [N, k]，y [N]
    # 为了效率：一次性算出所有特征的 MI（M=76 很小，完全可行）
    print("Computing mutual information for each feature...")
    mi = mutual_info_classif(X_train, y_train, discrete_features=False, random_state=args.seed)
    mi = np.asarray(mi, dtype=float)  # [M]
    # 对每个像素选最大 MI 的特征
    mapping = {}  # feat_idx -> (row, col)
    kept_feats = set()
    dropped_feats = []

    for (r, c), feats in pixel_to_feats.items():
        if len(feats) == 1:
            f = feats[0]
            mapping[int(f)] = [int(r), int(c)]
            kept_feats.add(int(f))
        else:
            best = max(feats, key=lambda f: mi[f])
            mapping[int(best)] = [int(r), int(c)]
            kept_feats.add(int(best))
            for f in feats:
                if f != best:
                    dropped_feats.append(int(f))

    print(f"Kept feats: {len(kept_feats)}/{M}, Dropped by collision: {len(dropped_feats)}")

    out = {
        "image_size": H,
        "num_features": int(M),
        "kept_features": sorted(list(kept_feats)),
        "dropped_features": sorted(list(set(dropped_feats))),
        "mapping": {str(k): v for k, v in mapping.items()},  # json key as str
        "mi": mi.tolist(),
        "tsne": {
            "perplexity": args.tsne_perplexity,
            "learning_rate": args.tsne_lr,
            "seed": args.seed,
        },
    }

    with open(os.path.join(args.out_dir, "mapping.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Saved:", os.path.join(args.out_dir, "mapping.json"))

if __name__ == "__main__":
    main()
