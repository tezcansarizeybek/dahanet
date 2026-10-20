import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from .model import uncertainty


def autocast(device):
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=device.type == "cuda")


def make_scaler(device):
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and not bf16)


class EMA:
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        ema_state, state = self.module.state_dict(), model.state_dict()
        floats = [k for k, v in ema_state.items() if v.is_floating_point()]
        torch._foreach_lerp_([ema_state[k] for k in floats], [state[k] for k in floats], 1 - decay)
        for k, v in ema_state.items():
            if not v.is_floating_point():
                v.copy_(state[k])

    def state_dict(self):
        return {"module": self.module.state_dict(), "steps": self.steps}

    def load_state_dict(self, state):
        self.module.load_state_dict(state["module"])
        self.steps = state["steps"]


def soft_cross_entropy(logits, targets):
    return -(targets * F.log_softmax(logits.float(), dim=-1)).sum(-1).mean()


def mix_batch(x, y, num_classes, smoothing=0.1, prob=0.5, mixup_alpha=0.2, cutmix_alpha=1.0):
    targets = F.one_hot(y, num_classes).float() * (1 - smoothing) + smoothing / num_classes
    if np.random.rand() > prob:
        return x, targets, y

    perm = torch.randperm(x.shape[0], device=x.device)
    if np.random.rand() < 0.5:
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        h, w = x.shape[2:]
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = np.random.randint(h), np.random.randint(w)
        y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
    targets = lam * targets + (1 - lam) * targets[perm]
    return x, targets, y if lam >= 0.5 else y[perm]


def compute_loss(logits, outputs, targets, aux_weight, cog_weight):
    loss = soft_cross_entropy(logits, targets)
    for out in outputs:
        loss = loss + aux_weight * soft_cross_entropy(out["aux"], targets)
        if "cog" in out:
            loss = loss + cog_weight * soft_cross_entropy(out["cog"], targets[out["index"]])
    return loss


def cosine_schedule(optimizer, warmup_steps, total_steps, min_ratio=1e-3):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_optimizer(model, lr, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim <= 1 or name.endswith("gamma") or "bank" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, fused=torch.cuda.is_available())


def train_one_epoch(model, ema, loader, optimizer, scheduler, scaler, cfg, device):
    model.train()
    total_loss, total_correct, total, routed, routed_total = 0.0, 0, 0, None, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x, targets, hard = mix_batch(x, y, cfg["num_classes"], cfg["label_smoothing"], cfg["mix_prob"])

        with autocast(device):
            logits, outputs = model(x, hard)
        loss = compute_loss(logits, outputs, targets, cfg["aux_weight"], cfg["cog_weight"])

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)

        total_loss += loss.item() * len(y)
        total_correct += (logits.argmax(-1) == y).sum().item()
        total += len(y)
        if outputs:
            batch_routed = torch.stack([out["routed"].float().sum() for out in outputs])
            routed = batch_routed if routed is None else routed + batch_routed
            routed_total += len(y)

    stats = {"loss": total_loss / total, "accuracy": 100 * total_correct / total}
    if routed is not None:
        stats["routing"] = (routed / routed_total).tolist()
    return stats


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all, labels_all, routed_all, entropy_all, margin_all = [], [], [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast(device):
            logits, outputs = model(x)
        logits_all.append(logits.float().cpu())
        labels_all.append(y)
        if outputs:
            routed_all.append(torch.stack([out["routed"] for out in outputs], dim=1).cpu())
            stats = [uncertainty(out["aux"].float().softmax(-1)) for out in outputs]
            entropy_all.append(torch.stack([s[0] for s in stats], dim=1).cpu())
            margin_all.append(torch.stack([s[1] for s in stats], dim=1).cpu())

    result = {"logits": torch.cat(logits_all).numpy(), "labels": torch.cat(labels_all).numpy()}
    if routed_all:
        result["routed"] = torch.cat(routed_all).numpy()
        result["entropy"] = torch.cat(entropy_all).numpy()
        result["margin"] = torch.cat(margin_all).numpy()
    return result


def expected_calibration_error(probs, labels, bins=15):
    confidence, prediction = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs((prediction[mask] == labels[mask]).mean() - confidence[mask].mean())
    return 100 * ece


def classification_metrics(logits, labels):
    probs = torch.from_numpy(logits).softmax(-1).numpy()
    pred = probs.argmax(1)
    metrics = {
        "accuracy": 100 * (pred == labels).mean(),
        "precision": 100 * precision_score(labels, pred, average="macro", zero_division=0),
        "recall": 100 * recall_score(labels, pred, average="macro", zero_division=0),
        "f1": 100 * f1_score(labels, pred, average="macro", zero_division=0),
        "nll": float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)).item()),
        "ece": expected_calibration_error(probs, labels),
    }
    try:
        metrics["auc"] = 100 * roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    except ValueError:
        metrics["auc"] = float("nan")
    return {k: float(v) for k, v in metrics.items()}


def evaluate(model, loader, device):
    result = predict(model, loader, device)
    metrics = classification_metrics(result["logits"], result["labels"])
    if "routed" in result:
        metrics["routing"] = result["routed"].mean(0).tolist()
    return metrics, result
