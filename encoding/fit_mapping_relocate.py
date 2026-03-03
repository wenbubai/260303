# magneto_torch/encoding/fit_mapping_relocate.py
import os, json, argparse
import numpy as np
from sklearn.manifold import TSNE
from sklearn.feature_selection import mutual_info_classif

def scale_to_unit(points: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mn = points.min(axis=0)
    mx = points.max(axis=0)
    return (points - mn) / (mx - mn + eps)

def spiral_offsets(max_r: int):
    """生成 (dr,dc) 的螺旋/同心圈偏移序列，优先近邻。"""
    yield (0, 0)
    for r in range(1, max_r + 1):
        for dr in range(-r, r + 1):
            yield (dr, -r)
            yield (dr,  r)
        for dc in range(-r + 1, r):
            yield (-r, dc)
            yield ( r, dc)

def relocate_to_free(row, col, occupied, H, W):
    max_r = max(H, W)
    for dr, dc in spiral_offsets(max_r):
        rr, cc = row + dr, col + dc
        if 0 <= rr < H and 0 <= cc < W and (rr, cc) not in occupied:
            return rr, cc
    raise RuntimeError("No free pixel found (grid too small).")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--image_size", type=int, default=25)
    ap.add_argument("--tsne_perplexity", type=float, default=30.0)
    ap.add_argument("--tsne_lr", type=float, default=200.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    X_train = np.load(os.path.join(args.np_dir, "X_train.npy"))
    y_train = np.load(os.path.join(args.np_dir, "y_train.npy"))
    N, M = X_train.shape
    H = W = args.image_size

    print(f"X_train: {X_train.shape}, X_feat(T'): {(M, N)}, image: {H}x{W}")

    X_feat = X_train.T  # [M,N]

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
    coords = tsne.fit_transform(X_feat)  # [M,2]
    coords01 = scale_to_unit(coords)

    # 初始量化落点
    cols0 = np.clip((coords01[:, 0] * (W - 1)).round().astype(int), 0, W - 1)
    rows0 = np.clip((coords01[:, 1] * (H - 1)).round().astype(int), 0, H - 1)

    # MI 用于 collision 时的优先级（先放 MI 高的）
    mi = mutual_info_classif(X_train, y_train, discrete_features=False, random_state=args.seed)
    mi = np.asarray(mi, dtype=float)

    order = np.argsort(-mi)  # MI 从高到低放置
    mapping = {}
    occupied = set()
    moved = 0
    collision_count = 0

    for f in order:
        r, c = int(rows0[f]), int(cols0[f])
        if (r, c) in occupied:
            collision_count += 1
            rr, cc = relocate_to_free(r, c, occupied, H, W)
            if (rr, cc) != (r, c):
                moved += 1
            r, c = rr, cc
        mapping[int(f)] = [int(r), int(c)]
        occupied.add((r, c))

    print(f"Initial collisions encountered: {collision_count}")
    print(f"Relocated features: {moved}")
    print(f"Unique pixels used: {len(occupied)}/{H*W}")
    print(f"Kept feats (after relocation): {len(mapping)}/{M}")

    out = {
        "image_size": H,
        "num_features": int(M),
        "kept_features": list(range(int(M))),  # 保留全部
        "dropped_features": [],
        "mapping": {str(k): v for k, v in mapping.items()},
        "mi": mi.tolist(),
        "tsne": {
            "perplexity": args.tsne_perplexity,
            "learning_rate": args.tsne_lr,
            "seed": args.seed,
        },
        "relocation": {
            "initial_collisions": int(collision_count),
            "relocated": int(moved),
            "unique_pixels": int(len(occupied)),
        }
    }

    with open(os.path.join(args.out_dir, "mapping.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Saved:", os.path.join(args.out_dir, "mapping.json"))

if __name__ == "__main__":
    main()
