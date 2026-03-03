# magneto_torch/encoding/transform_to_images_ordered.py
import os
import json
import argparse
import numpy as np
import torch


def ordered_encode(X: np.ndarray, H: int, W: int) -> torch.Tensor:
    """
    X: [N, D] float32/float64
    return: images [N, 1, H, W] float32
    Rule: flatten order fill row-major; remaining pixels padded with 0.
    """
    assert X.ndim == 2, f"X must be 2D [N,D], got {X.shape}"
    N, D = X.shape
    P = H * W
    if D > P:
        raise ValueError(f"Feature dim D={D} > H*W={P}. Increase image_size.")
    imgs = np.zeros((N, 1, H, W), dtype=np.float32)
    flat = imgs.reshape(N, P)
    flat[:, :D] = X.astype(np.float32)
    return torch.from_numpy(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np_dir", type=str, required=True, help="e.g., magneto_torch/artifacts/cicids17_np")
    ap.add_argument("--out_dir", type=str, required=True, help="e.g., magneto_torch/artifacts/cicids17_img10_ordered")
    ap.add_argument("--img_h", type=int, default=10)
    ap.add_argument("--img_w", type=int, default=10)
    ap.add_argument("--use_memmap", action="store_true", help="use np.load(..., mmap_mode='r') for large arrays")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mmap_mode = "r" if args.use_memmap else None

    # Load
    X_train = np.load(os.path.join(args.np_dir, "X_train.npy"), mmap_mode=mmap_mode)
    y_train = np.load(os.path.join(args.np_dir, "y_train.npy"), mmap_mode=mmap_mode)
    X_test  = np.load(os.path.join(args.np_dir, "X_test.npy"),  mmap_mode=mmap_mode)
    y_test  = np.load(os.path.join(args.np_dir, "y_test.npy"),  mmap_mode=mmap_mode)

    # Ensure in-memory arrays (memmap is fine; torch.from_numpy accepts it, but we cast to float32 anyway)
    X_train = np.asarray(X_train)
    X_test  = np.asarray(X_test)
    y_train = np.asarray(y_train).astype(np.int64)
    y_test  = np.asarray(y_test).astype(np.int64)

    # Encode
    print("Encoding train (ordered)...")
    train_imgs = ordered_encode(X_train, args.img_h, args.img_w)
    train_lbls = torch.from_numpy(y_train)

    print("Encoding test (ordered)...")
    test_imgs = ordered_encode(X_test, args.img_h, args.img_w)
    test_lbls = torch.from_numpy(y_test)

    # Save
    train_path = os.path.join(args.out_dir, "train.pt")
    test_path  = os.path.join(args.out_dir, "test.pt")

    torch.save({"images": train_imgs, "labels": train_lbls}, train_path)
    torch.save({"images": test_imgs, "labels": test_lbls}, test_path)

    # Meta (optional but useful for paper bookkeeping)
    meta = {
        "encoding": "ordered_grid",
        "img_h": args.img_h,
        "img_w": args.img_w,
        "X_dim": int(X_train.shape[1]),
        "train_n": int(X_train.shape[0]),
        "test_n": int(X_test.shape[0]),
        "note": "Row-major fill by feature index; zero padding to H*W."
    }
    with open(os.path.join(args.out_dir, "meta_ordered.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved: {train_path}")
    print(f"Saved: {test_path}")
    print(f"train: {tuple(train_imgs.shape)} test: {tuple(test_imgs.shape)}")
    # sanity: nonzero pixels count in first image
    nz = int((train_imgs[0] != 0).sum().item())
    print(f"Sanity: nonzero pixels in first train image: {nz} (should be <= X_dim)")


if __name__ == "__main__":
    main()
