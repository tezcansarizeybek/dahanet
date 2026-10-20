import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from dahanet.data import DATASETS, ImageList, build_datasets, build_transforms, folder_samples, image_hash, load_samples
from dahanet.engine import autocast, classification_metrics, predict
from dahanet.model import build_model

DATASET_ORDER = ["mnist", "cifar10", "cifar100", "tiny_imagenet", "flowers102", "brain_mri", "chest_ct"]
DATASET_NAMES = {"mnist": "MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tiny_imagenet": "Tiny-ImageNet",
                 "flowers102": "Oxford Flowers-102", "brain_mri": "Brain MRI", "chest_ct": "Chest CT"}
# class names for figure titles (label order of the datasets)
CLASS_NAMES = {"cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
               "brain_mri": ["glioma", "meningioma", "no tumor", "pituitary"]}


def load_run(run_dir, device):
    cfg = json.loads((run_dir / "config.json").read_text())
    spec = DATASETS[cfg["dataset"]]
    model = build_model(cfg["model"], spec["num_classes"], spec.get("in_chans", 3), spec["stem_stride"])
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval(), cfg


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def finished_runs(root):
    return sorted(p.parent for p in Path(root).glob("*/*/seed*/test_metrics.json"))


def dynamic_run(root, dataset, models, seed="seed0"):
    """First run of the given models that exists for this dataset"""
    for model in models:
        run = Path(root) / dataset / model / seed
        if (run / "test_predictions.npz").exists():
            return run
    return None


def set_router_policies(model, policies, rates=None):
    for i, router in enumerate(model.routers):
        router.policy = policies[i]
        router.random_rate = 0.0 if rates is None else float(rates[i])


@torch.no_grad()
def count_macs(model, shape, device):
    with FlopCounterMode(display=False) as counter:
        model(torch.zeros(shape, device=device))
    return counter.get_total_flops() / 2


def mac_profile(model, shape, device):
    """MACs with every DoA module skipped, and the extra MACs of the DoA module of each stage."""
    n = len(model.routers)
    if n == 0:
        return count_macs(model, shape, device), []
    policies = [r.policy for r in model.routers]
    set_router_policies(model, ["never"] * n)
    best = count_macs(model, shape, device)
    stage_cost = []
    for i in range(n):
        set_router_policies(model, ["always" if j == i else "never" for j in range(n)])
        stage_cost.append(count_macs(model, shape, device) - best)
    set_router_policies(model, policies)
    return best, stage_cost


def input_shape(dataset):
    spec = DATASETS[dataset]
    return 1, spec.get("in_chans", 3), spec["img_size"], spec["img_size"]


@torch.no_grad()
def latency_ms(model, images, device, warmup=20):
    for x in images[:warmup]:
        model(x.unsqueeze(0).to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for x in images:
        x = x.unsqueeze(0).to(device)
        tic = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - tic)
    return 1000 * float(np.median(times))


@torch.no_grad()
def throughput(model, images, device, batch_size, repeats=20):
    x = torch.stack([images[i % len(images)] for i in range(batch_size)]).to(device)
    for _ in range(5):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tic = time.perf_counter()
    for _ in range(repeats):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return batch_size * repeats / (time.perf_counter() - tic)


def summary(args):
    rows = []
    for run in finished_runs(args.runs):
        metrics = json.loads((run / "test_metrics.json").read_text())
        history = json.loads((run / "history.json").read_text())
        rows.append({"dataset": run.parts[-3], "model": run.parts[-2], "seed": run.parts[-1],
                     "val_accuracy": max(h["val"]["accuracy"] for h in history), **metrics})
    df = pd.DataFrame(rows)
    df.drop(columns=["routing"], errors="ignore").to_csv(Path(args.out) / "all_runs.csv", index=False)

    metrics = ["val_accuracy", "accuracy", "precision", "recall", "f1", "auc", "ece"]
    grouped = df.groupby(["dataset", "model"])
    table = grouped[metrics].agg(["mean", "std"]).round(2)
    table["runs"] = grouped.size()
    table["params_m"] = (grouped["params"].first() / 1e6).round(2)
    table.to_csv(Path(args.out) / "summary.csv")
    print(table.to_string())

    tests = []
    for dataset, group in df.groupby("dataset"):
        for reference_model in args.reference:
            reference = group[group.model == reference_model].set_index("seed")["accuracy"]
            if reference.empty:
                continue
            for model, other in group[group.model != reference_model].groupby("model"):
                other = other.set_index("seed")["accuracy"]
                common = reference.index.intersection(other.index)
                if len(common) >= 2:
                    t, p = stats.ttest_rel(reference[common], other[common])
                    tests.append({"dataset": dataset, "reference": reference_model, "model": model, "n": len(common),
                                  "diff": float((reference[common] - other[common]).mean()), "t": t, "p": p})
            break
    if tests:
        tests = pd.DataFrame(tests).round(4)
        tests.to_csv(Path(args.out) / "paired_tests.csv", index=False)
        print(tests.to_string())


def macs(args):
    """Routed fraction and best/average/worst MACs per image of every finished dynamic run."""
    device = torch.device("cpu")
    rows, profiles = [], {}
    for run in finished_runs(args.runs):
        predictions = np.load(run / "test_predictions.npz")
        if "routed" not in predictions:
            continue
        key = (run.parts[-3], run.parts[-2])
        if key not in profiles:
            model, _ = load_run(run, device)
            best, stage = mac_profile(model, input_shape(key[0]), device)
            profiles[key] = (best, np.array(stage))
        best, stage = profiles[key]
        rates = predictions["routed"].mean(0)
        rows.append({"dataset": key[0], "model": key[1], "seed": run.name,
                     "routed_any": 100 * float(predictions["routed"].any(1).mean()),
                     "gmacs_best": best / 1e9, "gmacs_avg": (best + float(rates @ stage)) / 1e9,
                     "gmacs_worst": (best + stage.sum()) / 1e9,
                     "doa_skipped": 100 * (1 - float(rates @ stage) / stage.sum()),
                     "stage_rates": np.round(rates, 4).tolist()})
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out) / "routing_and_macs.csv", index=False)
    table = df.groupby(["dataset", "model"])[["routed_any", "gmacs_best", "gmacs_avg", "gmacs_worst", "doa_skipped"]]
    print(table.agg(["mean", "std"]).round(3).to_string())


def latency(args):
    """GPU latency (batch size 1, mixed precision), CPU latency (float32) and throughput (batch size 64)"""
    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    torch.set_num_threads(args.threads)
    rows = []
    for dataset in args.datasets:
        spec = DATASETS[dataset]
        test = build_datasets(dataset, args.root)[2]
        images = [test[i][0] for i in np.random.default_rng(0).permutation(len(test))[:args.samples]]
        for name in args.models:
            model = build_model(name, spec["num_classes"], spec.get("in_chans", 3), spec["stem_stride"])
            weights = Path(args.runs) / dataset / name / "seed0" / "best.pt"
            if weights.exists():
                model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False)["model"])
            model.eval()
            policies = ["static"] if not model.routers else ["never", "dynamic", "always"]
            for policy in policies:
                if model.routers:
                    set_router_policies(model, [policy] * len(model.routers))
                row = {"dataset": dataset, "model": name, "policy": policy, "trained": weights.exists(),
                       "params_m": sum(p.numel() for p in model.parameters()) / 1e6}
                model.to(gpu)
                with autocast(gpu):
                    row["gpu_ms"] = latency_ms(model, images, gpu)
                    row["gpu_img_s"] = throughput(model, images, gpu, 64)
                model.to(cpu)
                row["cpu_ms"] = latency_ms(model, images[:args.cpu_samples], cpu, warmup=5)
                row["cpu_img_s"] = throughput(model, images, cpu, 64, repeats=3)
                row.update(gpu_name=torch.cuda.get_device_name(0), cpu_name=platform.processor())
                rows.append(row)
                print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(Path(args.out) / "latency.csv", index=False)


def sweep(args):
    """Scale the learned thresholds by alpha at inference and compare with random routing at the same rates"""
    device = torch.device("cuda")
    rows = []
    datasets = [d for d in args.datasets if dynamic_run(args.runs, d, args.model)]
    for dataset in datasets:
        model, _ = load_run(dynamic_run(args.runs, dataset, args.model), device)
        best, stage_cost = mac_profile(model, input_shape(dataset), device)
        loader = DataLoader(build_datasets(dataset, args.root)[2], 256, num_workers=args.workers)
        tau = [(r.tau_entropy.clone(), r.tau_margin.clone()) for r in model.routers]

        def evaluate(kind, value):
            result = predict(model, loader, device)
            rates = result["routed"].mean(0)
            rows.append({"dataset": dataset, "routing": kind, "value": value,
                         "accuracy": classification_metrics(result["logits"], result["labels"])["accuracy"],
                         "routed_any": float(result["routed"].any(1).mean()), "stage_rates": rates.round(4).tolist(),
                         "gmacs": (best + float(np.dot(rates, stage_cost))) / 1e9})
            print(rows[-1], flush=True)
            return rates

        for alpha in args.alphas:
            for router, (h, m) in zip(model.routers, tau):
                router.tau_entropy.copy_(h * alpha)
                router.tau_margin.copy_(m / alpha)
            rates = evaluate("uncertainty", alpha)
            set_router_policies(model, ["random"] * len(model.routers), rates)
            for seed in range(3):
                torch.manual_seed(seed)
                evaluate("random", alpha)
            set_router_policies(model, ["dynamic"] * len(model.routers))

    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out) / "threshold_sweep.csv", index=False)
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        part = df[df.dataset == dataset]
        dynamic = part[part.routing == "uncertainty"].sort_values("gmacs")
        random = part[part.routing == "random"].groupby("value")[["gmacs", "accuracy"]].agg(["mean", "std"])
        random = random.sort_values(("gmacs", "mean"))
        ax.plot(dynamic.gmacs, dynamic.accuracy, "o-", label="Uncertainty routing")
        ax.errorbar(random["gmacs"]["mean"], random["accuracy"]["mean"], yerr=random["accuracy"]["std"],
                    fmt="s--", capsize=2, label="Random routing (matched rate)")
        default = dynamic[np.isclose(dynamic.value, 1.0)]
        ax.scatter(default.gmacs, default.accuracy, s=120, facecolors="none", edgecolors="k", zorder=5,
                   label="Learned thresholds")
        ax.set_title(DATASET_NAMES[dataset])
        ax.set_xlabel("Average GMACs per image")
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, Path(args.out) / "fig_threshold_sweep")


def figures(args):
    out = Path(args.out)
    runs = [dynamic_run(args.runs, d, args.model) for d in DATASET_ORDER]
    runs = [r for r in runs if r is not None]

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for run in runs:
        history = json.loads((run / "history.json").read_text())
        rates = np.array([h["train"]["routing"] for h in history])
        ax.plot(rates.mean(1), label=DATASET_NAMES[run.parts[-3]])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Fraction routed to DoA (training)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, out / "fig_routing_over_training")

    names, per_stage = [], []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for run in runs:
        p = np.load(run / "test_predictions.npz")
        names.append(DATASET_NAMES[run.parts[-3]])
        per_stage.append(p["routed"].mean(0))
        probs = torch.from_numpy(p["logits"]).softmax(-1).numpy()
        entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(1) / np.log(probs.shape[1])
        axes[0].hist(entropy, bins=40, density=True, histtype="step", label=names[-1])
        aux_entropy = p["entropy"][:, -1] / np.log(probs.shape[1])
        edges = np.quantile(aux_entropy, np.linspace(0, 1, 11))
        bins = np.clip(np.digitize(aux_entropy, edges[1:-1]), 0, 9)
        rate = [p["routed"][bins == b].mean() for b in range(10)]
        centers = [aux_entropy[bins == b].mean() for b in range(10)]
        axes[1].plot(centers, rate, "o-", label=names[-1])
    axes[0].set_xlabel("Normalized predictive entropy")
    axes[0].set_ylabel("Density")
    axes[1].set_xlabel("Normalized auxiliary entropy (last routing stage)")
    axes[1].set_ylabel("Fraction of routing decisions to DoA")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, out / "fig_entropy_and_routing")

    per_stage = np.array(per_stage)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    width = 0.8 / per_stage.shape[1]
    for s in range(per_stage.shape[1]):
        ax.bar(np.arange(len(names)) + s * width, per_stage[:, s], width, label=f"Stage {s + 1}")
    ax.set_xticks(np.arange(len(names)) + width, names, rotation=20, fontsize=8)
    ax.set_ylabel("Fraction routed to DoA (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, out / "fig_routing_by_dataset")

    for run in runs:
        history = json.loads((run / "history.json").read_text())
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        axes[0].plot([h["train"]["loss"] for h in history], label="Training loss")
        axes[0].plot([h["val"]["nll"] for h in history], label="Validation loss")
        axes[1].plot([h["train"]["accuracy"] for h in history], label="Training accuracy")
        axes[1].plot([h["val"]["accuracy"] for h in history], label="Validation accuracy")
        for ax, label in zip(axes, ["Loss", "Accuracy (%)"]):
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        fig.suptitle(DATASET_NAMES[run.parts[-3]])
        fig.tight_layout()
        save(fig, out / f"fig_curves_{run.parts[-3]}")

    for dataset in ["brain_mri", "chest_ct"]:
        run = dynamic_run(args.runs, dataset, args.model)
        if run is None:
            continue
        p = np.load(run / "test_predictions.npz")
        probs = torch.from_numpy(p["logits"]).softmax(-1).numpy()
        confidence, correct = probs.max(1), probs.argmax(1) == p["labels"]
        edges = np.linspace(0, 1, 11)
        bins = np.clip(np.digitize(confidence, edges[1:-1]), 0, 9)
        accuracy = [correct[bins == b].mean() if (bins == b).any() else np.nan for b in range(10)]
        fig, ax = plt.subplots(figsize=(3.6, 3.4))
        ax.bar(edges[:-1] + 0.05, accuracy, width=0.1, edgecolor="k", alpha=0.7)
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(DATASET_NAMES[dataset])
        fig.tight_layout()
        save(fig, out / f"fig_reliability_{dataset}")

        routed = p["routed"].any(1)
        report = {
            "accuracy_routed": float(correct[routed].mean()) if routed.any() else None,
            "accuracy_not_routed": float(correct[~routed].mean()) if (~routed).any() else None,
            "fraction_routed": float(routed.mean()),
            "errors_routed": int((~correct & routed).sum()),
            "errors_total": int((~correct).sum()),
        }
        (out / f"error_analysis_{dataset}.json").write_text(json.dumps(report, indent=2))
        print(dataset, report)


def gradcam(args):
    """Grad-CAM of the last stage for routed test images, with every DoA module skipped and executed"""
    device = torch.device("cuda")
    run = dynamic_run(args.runs, args.datasets[0], args.model)
    model, cfg = load_run(run, device)
    spec = DATASETS[cfg["dataset"]]
    test = build_datasets(cfg["dataset"], args.root)[2]
    p = np.load(run / "test_predictions.npz")
    candidates = np.where(p["routed"].any(1))[0]
    chosen = np.random.default_rng(0).choice(candidates, size=min(args.samples, len(candidates)), replace=False)

    features = {}
    model.stages[-1].register_forward_hook(lambda m, i, o: features.__setitem__("x", o[0]))
    mean, std = (torch.tensor(s).view(-1, 1, 1) for s in spec["stats"])
    names = CLASS_NAMES.get(cfg["dataset"])
    name_of = (lambda k: names[k]) if names else str
    fig, axes = plt.subplots(len(chosen), 3, figsize=(6.6, 2.2 * len(chosen)))
    for row, index in zip(axes, chosen):
        x, label = test[int(index)]
        image = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        row[0].imshow(image)
        row[0].set_title(f"label: {name_of(label)}", fontsize=8)
        for ax, policy in zip(row[1:], ["never", "always"]):
            set_router_policies(model, [policy] * len(model.routers))
            logits, _ = model(x.unsqueeze(0).to(device))
            feature = features["x"]
            feature.retain_grad()
            pred = logits.argmax(-1).item()
            logits[0, pred].backward()
            weights = feature.grad.mean((2, 3), keepdim=True)
            cam = torch.relu((weights * feature).sum(1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=x.shape[1:], mode="bilinear")[0, 0]
            cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
            confidence = logits.softmax(-1)[0, pred].item()
            ax.imshow(image)
            ax.imshow(cam, cmap="jet", alpha=0.45)
            name = "Local path" if policy == "never" else "DoA path"
            ax.set_title(f"{name}: {name_of(pred)} ({confidence:.2f})", fontsize=8)
            model.zero_grad(set_to_none=True)
        for ax in row:
            ax.axis("off")
    set_router_policies(model, ["dynamic"] * len(model.routers))
    fig.tight_layout()
    save(fig, Path(args.out) / f"fig_gradcam_{cfg['dataset']}")


def thresholds(args):
    rows = []
    for run in finished_runs(args.runs):
        if not (run / "best.pt").exists():
            continue
        state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"]
        if "stages.0.router.tau_entropy" not in state:
            continue
        for stage in range(4):
            key = f"stages.{stage}.router"
            rows.append({"dataset": run.parts[-3], "model": run.parts[-2], "seed": run.parts[-1], "stage": stage + 1,
                         "tau_entropy": float(state[f"{key}.tau_entropy"]),
                         "tau_margin": float(state[f"{key}.tau_margin"])})
    df = pd.DataFrame(rows)
    df.to_csv(Path(args.out) / "thresholds.csv", index=False)
    table = df.groupby(["dataset", "model", "stage"])[["tau_entropy", "tau_margin"]].agg(["mean", "std"]).round(3)
    print(table.to_string())


def splits(args):
    """Write the file lists of the fixed splits, relative to the dataset root."""
    root = Path(args.root)
    out = Path(args.out)
    for dataset in args.datasets:
        rows = []
        for split, samples in zip(["train", "val", "test"], load_samples(dataset, root)):
            rows += [{"split": split, "path": Path(path).relative_to(root).as_posix(), "label": label}
                     for path, label in samples]
        pd.DataFrame(rows).to_csv(out / f"{dataset}.csv", index=False)
        print(dataset, pd.DataFrame(rows).split.value_counts().to_dict())


EXTERNAL_BRAIN = {
    "pmram": ("pmram_raw/Raw", {"512Glioma": "glioma", "512Meningioma": "meningioma", "512Normal": "notumor",
                                "512Pituitary": "pituitary"}),
    "bdneuro": ("bdneuro", {"glioma": "glioma", "meningioma": "meningioma", "no_tumor": "notumor", "pituitary": "pituitary"}),
}


def hash_bits(paths):
    return np.unpackbits(np.frombuffer(b"".join(image_hash(str(p)) for p in paths), dtype=np.uint8).reshape(len(paths), -1), axis=1)


def nearest_distance(query, reference, chunk=256):
    return np.concatenate([(query[i:i + chunk, None] != reference[None]).sum(-1).min(1) for i in range(0, len(query), chunk)])


def external_samples(root, min_distance):
    """External Brain MRI images whose difference hash differs from every Kaggle image in more than min_distance bits"""
    root = Path(root)
    training, classes = folder_samples(root / "brain_mri" / "Training")
    testing, _ = folder_samples(root / "brain_mri" / "Testing", classes)
    reference = hash_bits([p for p, _ in training + testing])
    selected, counts, kept_hashes = {}, {}, set()
    for source, (folder, mapping) in EXTERNAL_BRAIN.items():
        files = sorted(p for p in (root / folder).rglob("*")
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.parent.name in mapping)
        distance = nearest_distance(hash_bits(files), reference)
        samples = []
        for path, d in zip(files, distance):
            h = image_hash(str(path))
            if d > min_distance and h not in kept_hashes:
                kept_hashes.add(h)
                samples.append((str(path), classes.index(mapping[path.parent.name])))
        selected[source] = samples
        counts[source] = {"images": len(files), "kept": len(samples),
                          "per_class": np.bincount([y for _, y in samples], minlength=len(classes)).tolist()}
    return selected, counts, classes


def external(args):
    device = torch.device("cuda")
    selected, counts, classes = external_samples(args.root, args.min_distance)
    selected["combined"] = [s for source in EXTERNAL_BRAIN for s in selected[source]]
    (Path(args.out) / "external_counts.json").write_text(json.dumps({"classes": classes, **counts}, indent=2))
    print(json.dumps(counts))
    rows = []
    for run in finished_runs(args.runs):
        if run.parts[-3] != "brain_mri":
            continue
        model, cfg = load_run(run, device)
        for source, samples in selected.items():
            dataset = ImageList(samples, build_transforms("brain_mri", False))
            result = predict(model, DataLoader(dataset, 64, num_workers=args.workers), device)
            row = {"model": cfg["model"], "seed": run.name, "source": source, "images": len(samples),
                   **classification_metrics(result["logits"], result["labels"])}
            if "routed" in result:
                routed = result["routed"].any(1)
                correct = result["logits"].argmax(1) == result["labels"]
                row.update(routed=float(routed.mean()), accuracy_routed=float(correct[routed].mean()),
                           accuracy_bypassed=float(correct[~routed].mean()) if (~routed).any() else float("nan"),
                           errors_routed=float((~correct & routed).sum() / max(1, (~correct).sum())))
            rows.append(row)
            print(json.dumps(row))
    pd.DataFrame(rows).to_csv(Path(args.out) / "external_validation.csv", index=False)


COMMANDS = {"summary": summary, "macs": macs, "latency": latency, "sweep": sweep, "figures": figures,
            "gradcam": gradcam, "thresholds": thresholds, "splits": splits, "external": external}


def main():
    parser = argparse.ArgumentParser(description="Tables, costs, latency and figures from finished runs")
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--root", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100", "tiny_imagenet"])
    parser.add_argument("--model", nargs="+", default=["dahanet_s", "dahanet"],
                        help="dynamic model(s) used for sweep, figures and gradcam; the first one found is used")
    parser.add_argument("--models", nargs="+", default=["local", "dahanet", "mobilevit_xs", "efficientnet_b0", "resnet18"],
                        help="models measured by the latency command")
    parser.add_argument("--reference", nargs="+", default=["dahanet_s", "dahanet"],
                        help="model compared with all others in the paired t-tests")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 1e6])
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--cpu-samples", type=int, default=100)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-distance", type=int, default=32)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
