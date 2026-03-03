# magneto_torch/train/train_cnn_baseline.py
import os, argparse, time
import torch
import torch.nn as nn

import random, numpy as np, torch

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from magneto_torch.models.cnn2d import MagnetoCNN2D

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
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        ys.append(y.cpu())
        ps.append(pred.cpu())
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(ps).numpy()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=1)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return acc, f1, prec, rec, cm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pt", type=str, required=True)
    ap.add_argument("--test_pt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="magneto_torch/artifacts/cnn_baseline")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    
    ap.add_argument("--img_h", type=int, default=10)
    ap.add_argument("--img_w", type=int, default=10)

    ap.add_argument("--dropout", type=float, default=0.5)
    # ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kernel", type=int, default=3)  # 可选：若你愿意让CNN kernel可变

    #260104
    ap.add_argument("--sched", type=str, default="none", choices=["none", "cosine", "step"])
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--step_size", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=0.5)



    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = PTDataset(args.train_pt)
    test_ds = PTDataset(args.test_pt)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # model = MagnetoCNN2D(in_ch=1, num_classes=2, dropout=0.5).to(device)
    # model = MagnetoCNN2D(in_ch=1, num_classes=2, dropout=0.5, img_h=args.img_h, img_w=args.img_w).to(device)
    model = MagnetoCNN2D(in_ch=1, num_classes=2, dropout=args.dropout, img_h=args.img_h, img_w=args.img_w).to(device)


    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None
    if args.sched == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=args.epochs, eta_min=args.min_lr
        )
    elif args.sched == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optim, step_size=args.step_size, gamma=args.gamma
        )


    best_f1 = -1.0
    best_path = os.path.join(args.out_dir, "best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()
            running += loss.item()

        acc, f1, prec, rec, cm = evaluate(model, test_loader, device)

        if scheduler is not None:
            scheduler.step()

        dt = time.time() - t0
        avg_loss = running / max(1, len(train_loader))

        print(f"Epoch {epoch:02d} | loss {avg_loss:.4f} | "
              f"acc {acc:.4f} f1 {f1:.4f} P {prec:.4f} R {rec:.4f} | time {dt:.1f}s")
        print("Confusion matrix:\n", cm)

        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "epoch": epoch, "f1": f1}, best_path)
            print("Saved best to", best_path)

    print("Done. Best F1:", best_f1)

if __name__ == "__main__":
    main()
