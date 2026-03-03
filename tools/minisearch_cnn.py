import itertools, json, os, re, subprocess, time

TRAIN_PT = "magneto_torch/artifacts/cicids17_img25_reloc/train_balanced_acgan.pt"
TEST_PT  = "magneto_torch/artifacts/cicids17_img25_reloc/test.pt"

OUTROOT = "magneto_torch/artifacts/minisearch_cnn_img25"
LOGROOT = "magneto_torch/logs/minisearch_cnn_img25"
os.makedirs(OUTROOT, exist_ok=True)
os.makedirs(LOGROOT, exist_ok=True)

def run_one(cfg):
    tag = (
        f"lr{cfg['lr']}_wd{cfg['wd']}_do{cfg['dropout']}_bs{cfg['bs']}_s{cfg['seed']}"
    )
    out_dir = os.path.join(OUTROOT, tag)
    log_fn  = os.path.join(LOGROOT, f"{tag}.log")
    os.makedirs(out_dir, exist_ok=True)

    cmd = [
        "python", "-m", "magneto_torch.train.train_cnn_baseline",
        "--train_pt", TRAIN_PT,
        "--test_pt", TEST_PT,
        "--out_dir", out_dir,
        "--epochs", str(cfg["epochs"]),
        "--batch_size", str(cfg["bs"]),
        "--lr", str(cfg["lr"]),
        "--num_workers", str(cfg["nw"]),
        "--img_h", "25", "--img_w", "25",
        "--dropout", str(cfg["dropout"]),
        "--weight_decay", str(cfg["wd"]),
        "--seed", str(cfg["seed"]),
    ]

    t0 = time.time()
    with open(log_fn, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0

    best_f1 = None
    best_line = None
    with open(log_fn, "r") as f:
        for line in f:
            m = re.search(r"Done\. Best F1:\s*([0-9]*\.[0-9]+)", line)
            if m:
                best_f1 = float(m.group(1))
            # 也记录出现 "Saved best" 前一行作为 best epoch 近似线索（可选）
            if "Epoch" in line and "f1" in line:
                best_line = line.strip()

    return {
        "tag": tag,
        "cfg": cfg,
        "best_f1": best_f1,
        "log": log_fn,
        "out_dir": out_dir,
        "wall_sec": dt,
    }

def main():
    # 这是“最小但有效”的搜索空间：12 组（你也可以扩大）
    lrs      = [1e-3, 5e-4, 2e-4]
    wds      = [0.0, 1e-4]
    dropouts = [0.3, 0.5]
    bss      = [512, 1024]
    seeds    = [42]  # 想更严谨可加 [7, 42, 2025]
    epochs   = 15
    nw       = 4

    grid = list(itertools.product(lrs, wds, dropouts, bss, seeds))
    results = []
    print(f"Total runs: {len(grid)}")

    for lr, wd, do, bs, seed in grid:
        cfg = {"lr": lr, "wd": wd, "dropout": do, "bs": bs, "seed": seed, "epochs": epochs, "nw": nw}
        print("Running:", cfg)
        r = run_one(cfg)
        results.append(r)
        # 每次跑完立刻把中间结果落盘，防止意外中断
        with open(os.path.join(OUTROOT, "results.jsonl"), "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 排序输出 top 10
    ok = [r for r in results if r["best_f1"] is not None]
    ok.sort(key=lambda x: x["best_f1"], reverse=True)
    print("\nTop results:")
    for r in ok[:10]:
        print(r["best_f1"], r["tag"], "log=", r["log"])

if __name__ == "__main__":
    main()
