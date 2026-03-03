# magneto_torch/encoding/transform_to_images.py
import os, json, argparse
import numpy as np
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np_dir", type=str, required=True)
    ap.add_argument("--map_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    X_train = np.load(os.path.join(args.np_dir, "X_train.npy"))  # [N, M], already scaled to [0,1]
    y_train = np.load(os.path.join(args.np_dir, "y_train.npy")).astype(np.int64)
    X_test  = np.load(os.path.join(args.np_dir, "X_test.npy"))
    y_test  = np.load(os.path.join(args.np_dir, "y_test.npy")).astype(np.int64)

    with open(os.path.join(args.map_dir, "mapping.json"), "r", encoding="utf-8") as f:
        mp = json.load(f)

    H = W = int(mp["image_size"])
    mapping = {int(k): v for k, v in mp["mapping"].items()}  # feat -> [r,c]
    kept = sorted([int(x) for x in mp["kept_features"]])

    def encode(X: np.ndarray) -> torch.Tensor:
        N, M = X.shape
        imgs = torch.zeros((N, 1, H, W), dtype=torch.float32)
        for f in kept:
            r, c = mapping[f]
            imgs[:, 0, r, c] = torch.from_numpy(X[:, f]).float()
        return imgs

    print("Encoding train...")
    imgs_train = encode(X_train)
    print("Encoding test...")
    imgs_test = encode(X_test)

    torch.save(
        {"images": imgs_train, "labels": torch.from_numpy(y_train)},
        os.path.join(args.out_dir, "train.pt")
    )
    torch.save(
        {"images": imgs_test, "labels": torch.from_numpy(y_test)},
        os.path.join(args.out_dir, "test.pt")
    )

    print("Saved:", os.path.join(args.out_dir, "train.pt"))
    print("Saved:", os.path.join(args.out_dir, "test.pt"))
    print("train:", tuple(imgs_train.shape), "test:", tuple(imgs_test.shape))
    # 额外 sanity: 非零像素数（每张图应等于 kept 特征数，除非某些特征全为 0）
    nnz = (imgs_train[0,0] != 0).sum().item()
    print("Sanity: nonzero pixels in first train image:", nnz, "kept:", len(kept))

if __name__ == "__main__":
    main()
