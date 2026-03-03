# magneto_torch/train/train_acgan.py
import os, argparse, time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from magneto_torch.models.acgan import ACGAN_G, ACGAN_D

class PTDataset(Dataset):
    def __init__(self, pt_path):
        obj = torch.load(pt_path, map_location="cpu")
        self.x = obj["images"].float()
        self.y = obj["labels"].long()

    def __len__(self):
        return self.y.numel()

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

@torch.no_grad()
def sample_grid(G, device, out_path, n=64, z_dim=100, label=1):
    # 仅保存张量网格（不依赖 torchvision，避免版本坑）
    z = torch.rand(n, z_dim, device=device) * 2 - 1
    y = torch.full((n,), int(label), dtype=torch.long, device=device)
    imgs = G(z, y).detach().cpu()  # [n,1,10,10]
    torch.save(imgs, out_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--z_dim", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--img_h", type=int, default=10)
    ap.add_argument("--img_w", type=int, default=10)


    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ds = PTDataset(args.train_pt)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True)

    # G = ACGAN_G(z_dim=args.z_dim, num_classes=2, img_h=10, img_w=10).to(device)
    # D = ACGAN_D(num_classes=2, img_h=10, img_w=10).to(device)
    G = ACGAN_G(z_dim=args.z_dim, num_classes=2, img_h=args.img_h, img_w=args.img_w).to(device)
    D = ACGAN_D(num_classes=2, img_h=args.img_h, img_w=args.img_w).to(device)


    bce = nn.BCEWithLogitsLoss()
    ce  = nn.CrossEntropyLoss()

    optG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    real_label = 1.0
    fake_label = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        G.train(); D.train()

        lossD_sum = 0.0
        lossG_sum = 0.0

        for x_real, y_real in loader:
            x_real = x_real.to(device, non_blocking=True)
            y_real = y_real.to(device, non_blocking=True)

            bs = x_real.size(0)

            # ---------------------
            # Train D
            # ---------------------
            optD.zero_grad(set_to_none=True)

            adv_real, cls_real = D(x_real)
            lab_real = torch.full((bs, 1), real_label, device=device)
            lossD_real = bce(adv_real, lab_real) + ce(cls_real, y_real)

            z = torch.rand(bs, args.z_dim, device=device) * 2 - 1
            y_fake = torch.randint(0, 2, (bs,), device=device)
            x_fake = G(z, y_fake).detach()
            adv_fake, cls_fake = D(x_fake)
            lab_fake = torch.full((bs, 1), fake_label, device=device)
            lossD_fake = bce(adv_fake, lab_fake) + ce(cls_fake, y_fake)

            lossD = lossD_real + lossD_fake
            lossD.backward()
            optD.step()

            # ---------------------
            # Train G
            # ---------------------
            optG.zero_grad(set_to_none=True)

            z = torch.rand(bs, args.z_dim, device=device) * 2 - 1
            y_gen = torch.randint(0, 2, (bs,), device=device)
            x_gen = G(z, y_gen)
            adv_gen, cls_gen = D(x_gen)
            lab_gen = torch.full((bs, 1), real_label, device=device)

            # 让 D 把生成样本判真 + 类别判对
            lossG = bce(adv_gen, lab_gen) + ce(cls_gen, y_gen)
            lossG.backward()
            optG.step()

            lossD_sum += lossD.item()
            lossG_sum += lossG.item()

        dt = time.time() - t0
        print(f"Epoch {epoch:03d} | lossD {lossD_sum/len(loader):.4f} | lossG {lossG_sum/len(loader):.4f} | {dt:.1f}s")

        # 每 5 epoch 存一次 checkpoint + 采样张量
        if epoch % 5 == 0:
            ckpt = {
                "G": G.state_dict(),
                "D": D.state_dict(),
                "epoch": epoch,
            }
            torch.save(ckpt, os.path.join(args.out_dir, f"acgan_ep{epoch:03d}.pt"))
            sample_grid(G, device, os.path.join(args.out_dir, f"samples_attack_ep{epoch:03d}.pt"), n=64, z_dim=args.z_dim, label=1)

    torch.save({"G": G.state_dict(), "D": D.state_dict(), "epoch": args.epochs},
               os.path.join(args.out_dir, "acgan_final.pt"))
    print("Saved final:", os.path.join(args.out_dir, "acgan_final.pt"))

if __name__ == "__main__":
    main()
