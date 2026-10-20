import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dahanet.data import DATASETS, build_datasets
from dahanet.engine import EMA, build_optimizer, cosine_schedule, evaluate, make_scaler, train_one_epoch
from dahanet.model import build_model

PRESETS = {
    "mnist": dict(epochs=30, batch_size=256, lr=1e-3),
    "cifar10": dict(epochs=200, batch_size=256, lr=1e-3),
    "cifar100": dict(epochs=200, batch_size=256, lr=1e-3),
    "tiny_imagenet": dict(epochs=100, batch_size=256, lr=1e-3),
    "flowers102": dict(epochs=400, batch_size=64, lr=1e-3),
    "brain_mri": dict(epochs=200, batch_size=64, lr=1e-3, patience=40),
    "chest_ct": dict(epochs=300, batch_size=32, lr=5e-4),
}

DEFAULTS = dict(
    weight_decay=0.05,
    warmup_epochs=12,
    label_smoothing=0.02,
    mix_prob=0.5,
    aux_weight=0.05,
    cog_weight=0.05,
    ema_decay=0.99965,
    grad_clip=1.0,
    checkpoint_every=5,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(dataset, root, batch_size, workers):
    train, val, test = build_datasets(dataset, root)
    return (
        DataLoader(train, batch_size, shuffle=True, drop_last=True, num_workers=workers, pin_memory=True,
                   persistent_workers=workers > 0),
        DataLoader(val, batch_size * 2, num_workers=2, pin_memory=True, persistent_workers=True),
        DataLoader(test, batch_size * 2, num_workers=2, pin_memory=True),
    )


def environment():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"gpu": gpu, "cpu": platform.processor(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": platform.python_version()}


def make_config(dataset, model_name, seed, args):
    spec = DATASETS[dataset]
    cfg = {**DEFAULTS, **PRESETS[dataset], "dataset": dataset, "model": model_name, "seed": seed,
           "num_classes": spec["num_classes"], "img_size": spec["img_size"], "environment": environment()}
    for key in ("epochs", "lr", "checkpoint_every"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.patience is not None:
        cfg.pop("patience", None)
        if args.patience > 0:
            cfg["patience"] = args.patience
    return cfg


def run(dataset, model_name, seed, args):
    name = f"{model_name}_{args.tag}" if args.tag else model_name
    out_dir = Path(args.out) / dataset / name / f"seed{seed}"
    if (out_dir / ("val_metrics.json" if args.val_only else "test_metrics.json")).exists():
        print(f"skip {out_dir} (finished)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_config(dataset, model_name, seed, args)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    seed_everything(seed)
    device = torch.device("cuda")
    train_loader, val_loader, test_loader = make_loaders(dataset, args.root, cfg["batch_size"], args.workers)
    spec = DATASETS[dataset]
    model = build_model(model_name, spec["num_classes"], spec.get("in_chans", 3), spec["stem_stride"]).to(device)
    ema = EMA(model, cfg["ema_decay"])
    optimizer = build_optimizer(model, cfg["lr"], cfg["weight_decay"])
    scaler = make_scaler(device)
    steps = len(train_loader)
    scheduler = cosine_schedule(optimizer, cfg["warmup_epochs"] * steps, cfg["epochs"] * steps)

    start, best, history = 0, -1.0, []
    if (out_dir / "last.pt").exists():
        state = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, history = state["epoch"] + 1, state["history"]
        best = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)["val_accuracy"]
        print(f"resume {out_dir} from epoch {start}")

    for epoch in range(start, cfg["epochs"]):
        tic = time.time()
        train_stats = train_one_epoch(model, ema, train_loader, optimizer, scheduler, scaler, cfg, device)
        val_metrics, _ = evaluate(ema.module, val_loader, device)
        history.append({"epoch": epoch, "time": time.time() - tic, "lr": scheduler.get_last_lr()[0],
                        "train": train_stats, "val": val_metrics})

        if val_metrics["accuracy"] > best:
            best = val_metrics["accuracy"]
            torch.save({"model": ema.module.state_dict(), "config": cfg, "epoch": epoch, "val_accuracy": best},
                       out_dir / "best.pt")
        if (epoch + 1) % cfg["checkpoint_every"] == 0:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                        "history": history}, out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))

        line = (f"{dataset}/{name}/seed{seed} epoch {epoch:3d} | loss {train_stats['loss']:.3f} "
                f"| val {val_metrics['accuracy']:.2f} (best {best:.2f}) | {history[-1]['time']:.0f}s")
        if "routing" in train_stats:
            line += " | routing " + ", ".join(f"{r:.2f}" for r in train_stats["routing"])
        print(line, flush=True)
        best_epoch = int(np.argmax([h["val"]["accuracy"] for h in history]))
        if "patience" in cfg and epoch - best_epoch >= cfg["patience"]:
            print(f"early stopping at epoch {epoch}", flush=True)
            break

    best_epoch = int(np.argmax([h["val"]["accuracy"] for h in history]))
    params = sum(p.numel() for p in model.parameters())
    if args.val_only:
        summary = {**history[best_epoch]["val"], "best_epoch": best_epoch, "epochs_trained": len(history), "params": params}
        (out_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2))
        (out_dir / "last.pt").unlink(missing_ok=True)
        print(f"{dataset}/{name}/seed{seed} validation accuracy {summary['accuracy']:.2f}")
        return

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False)["model"])
    test_metrics, predictions = evaluate(model, test_loader, device)
    test_metrics.update(best_epoch=best_epoch, epochs_trained=len(history), params=params)
    np.savez_compressed(out_dir / "test_predictions.npz", **predictions)
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    (out_dir / "last.pt").unlink(missing_ok=True)
    print(f"{dataset}/{name}/seed{seed} test accuracy {test_metrics['accuracy']:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Train DAHANet, its ablation variants and the baselines.")
    parser.add_argument("--dataset", nargs="+", required=True, choices=list(DATASETS))
    parser.add_argument("--model", nargs="+", default=["dahanet"])
    parser.add_argument("--seed", nargs="+", type=int, default=[0])
    parser.add_argument("--root", default="data", help="dataset root directory")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--epochs", type=int, help="override the preset number of epochs")
    parser.add_argument("--lr", type=float, help="override the preset peak learning rate")
    parser.add_argument("--patience", type=int, help="early-stopping patience in epochs (0 disables it)")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--tag", default="", help="suffix for the run directory, e.g. for schedule selection")
    parser.add_argument("--val-only", action="store_true",
                        help="report the validation accuracy only and never evaluate the test split")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for seed in args.seed:
        for dataset in args.dataset:
            for model_name in args.model:
                run(dataset, model_name, seed, args)


if __name__ == "__main__":
    main()
