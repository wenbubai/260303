# magneto_torch/augment/make_balanced_train.py
import os, argparse
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig_train", type=str, required=True)
    ap.add_argument("--gen_attack", type=str, required=True)
    ap.add_argument("--out_train", type=str, required=True)
    args = ap.parse_args()

    orig = torch.load(args.orig_train, map_location="cpu")
    gen  = torch.load(args.gen_attack, map_location="cpu")

    x = torch.cat([orig["images"], gen["images"]], dim=0)
    y = torch.cat([orig["labels"], gen["labels"]], dim=0)

    torch.save({"images": x, "labels": y}, args.out_train)

    n_benign = int((y == 0).sum())
    n_attack = int((y == 1).sum())
    print("Saved balanced train:", args.out_train)
    print(f"Benign: {n_benign}, Attack: {n_attack}, Total: {len(y)}")

if __name__ == "__main__":
    main()
