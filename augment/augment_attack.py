# magneto_torch/augment/augment_attack.py
import os, argparse
import torch
from magneto_torch.models.acgan import ACGAN_G

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acgan_ckpt", type=str, required=True)
    ap.add_argument("--n_gen", type=int, default=60000)
    ap.add_argument("--z_dim", type=int, default=100)
    ap.add_argument("--out_pt", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")


    ap.add_argument("--img_h", type=int, default=10)
    ap.add_argument("--img_w", type=int, default=10)


    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.acgan_ckpt, map_location=device)
    # G = ACGAN_G(z_dim=args.z_dim, num_classes=2, img_h=10, img_w=10).to(device)
    G = ACGAN_G(z_dim=args.z_dim, num_classes=2, img_h=args.img_h, img_w=args.img_w).to(device)

    G.load_state_dict(ckpt["G"])
    G.eval()

    bs = 1024
    imgs = []
    labels = []

    with torch.no_grad():
        for i in range(0, args.n_gen, bs):
            cur = min(bs, args.n_gen - i)
            z = torch.rand(cur, args.z_dim, device=device) * 2 - 1
            y = torch.ones(cur, dtype=torch.long, device=device)  # Attack=1
            x = G(z, y).cpu()
            imgs.append(x)
            labels.append(torch.ones(cur, dtype=torch.long))

    imgs = torch.cat(imgs, dim=0)
    labels = torch.cat(labels, dim=0)

    torch.save({"images": imgs, "labels": labels}, args.out_pt)
    print("Saved generated attack samples:", args.out_pt)
    print("Shape:", imgs.shape)

if __name__ == "__main__":
    main()
