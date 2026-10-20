import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


VARIANTS = {
    "baseline": dict(mixing=False, attention=None),
    "local": dict(mixing=True, attention=None),
    "local_aux": dict(mixing=True, attention="aux"),
    "se": dict(mixing=True, attention="se"),
    "cbam": dict(mixing=True, attention="cbam"),
    "linear": dict(mixing=True, attention="linear"),
    "doa": dict(mixing=True, attention="doa", policy="always"),
    "dahanet": dict(mixing=True, attention="doa", policy="dynamic"),
}

SIZES = {
    "dahanet_s": ("dahanet", dict(widths=(64, 128, 224, 352), heads=(2, 3, 4, 6))),
    "local_s": ("local", dict(widths=(64, 128, 224, 352), heads=(2, 3, 4, 6))),
}

TORCHVISION_BASELINES = {"shufflenet_v2_x1_0": torchvision.models.shufflenet_v2_x1_0}


def conv_bn_act(c_in, c_out, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride, 1, groups=groups, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


def drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    mask = x.new_empty(x.shape[0], 1, 1, 1).bernoulli_(1 - p)
    return x * mask / (1 - p)


def uncertainty(probs):
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    top2 = probs.topk(2, dim=-1).values
    return entropy, top2[:, 0] - top2[:, 1]


def sparse_attention(q, k, v, heads, topk):
    b, n, inner = q.shape
    q, k, v = (t.reshape(b, -1, heads, inner // heads).transpose(1, 2) for t in (q, k, v))
    scores = q @ k.transpose(-2, -1) * q.shape[-1] ** -0.5
    if topk < scores.shape[-1]:
        kth = scores.topk(topk, dim=-1).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))
    out = scores.softmax(dim=-1) @ v
    return out.transpose(1, 2).reshape(b, n, inner)


class Stem(nn.Sequential):
    def __init__(self, in_chans, dim, stride):
        n_down = int(math.log2(stride))
        strides = [2] * n_down + [1] * max(0, 2 - n_down)
        channels = [in_chans] + [dim] * len(strides)
        super().__init__(*(conv_bn_act(channels[i], channels[i + 1], s) for i, s in enumerate(strides)))


class ConvBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale=1e-3):
        super().__init__()
        self.dw = conv_bn_act(dim, dim, groups=dim)
        self.pw = nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), nn.BatchNorm2d(dim))
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale))
        self.drop_path = drop_path

    def forward(self, x):
        return x + drop_path(self.gamma * self.pw(self.dw(x)), self.drop_path, self.training)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, dim_head=32, window=4, shift=0):
        super().__init__()
        self.heads, self.dim_head, self.window, self.shift = heads, dim_head, window, shift
        self.norm = nn.BatchNorm2d(dim)
        self.qkv = nn.Conv2d(dim, 3 * heads * dim_head, 1, bias=False)
        self.proj = nn.Conv2d(heads * dim_head, dim, 1, bias=False)

    def forward(self, x):
        b, _, h, w = x.shape
        s = self.window
        y = self.norm(x)
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), dims=(2, 3))
        y = F.pad(y, (0, -w % s, 0, -h % s))
        hn, wn = y.shape[2] // s, y.shape[3] // s
        qkv = self.qkv(y).reshape(b, 3, self.heads, self.dim_head, hn, s, wn, s)
        q, k, v = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3).reshape(3, b * hn * wn, self.heads, s * s, self.dim_head)
        attn = (q @ k.transpose(-2, -1) * self.dim_head ** -0.5).softmax(dim=-1)
        out = (attn @ v).reshape(b, hn, wn, self.heads, s, s, self.dim_head).permute(0, 3, 6, 1, 4, 2, 5)
        out = out.reshape(b, -1, hn * s, wn * s)[:, :, :h, :w]
        if self.shift:
            out = torch.roll(out, (self.shift, self.shift), dims=(2, 3))
        return x + self.proj(out)


class SqueezeExcitation(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
        )

    def forward(self, x):
        return x * self.fc(x.mean((2, 3), keepdim=True)).sigmoid()


class CBAM(nn.Module):
    def __init__(self, dim, reduction=4, kernel_size=7):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        x = x * (self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True))).sigmoid()
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * self.spatial(pooled).sigmoid()


class LinearAttention(nn.Module):
    def __init__(self, dim, heads, dim_head=32):
        super().__init__()
        self.heads = heads
        self.norm = nn.BatchNorm2d(dim)
        self.qkv = nn.Conv2d(dim, 3 * heads * dim_head, 1, bias=False)
        self.proj = nn.Conv2d(heads * dim_head, dim, 1, bias=False)

    def forward(self, x):
        b, _, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, -1, h * w).unbind(1)
        q, k = F.elu(q) + 1, F.elu(k) + 1
        context = k @ v.transpose(-2, -1)
        out = (context.transpose(-2, -1) @ q) / (k.sum(-1, keepdim=True).transpose(-2, -1) @ q + 1e-6)
        return x + self.proj(out.reshape(b, -1, h, w))


class DecisionOrientedAttention(nn.Module):
    def __init__(self, dim, num_classes, heads, dim_head=32, latents=16, groups=3, topk=2,
                 topk_tokens=16, temperature=1.2, layer_scale=0.1):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.topk, self.topk_tokens, self.temperature = heads, topk, topk_tokens, temperature
        self.bank = nn.Parameter(torch.randn(groups, latents, inner) * 0.02)
        self.group_proj = nn.Linear(num_classes, groups, bias=False)
        self.context = nn.Linear(dim, inner)
        self.norm = nn.GroupNorm(1, dim)
        self.feat_q = nn.Conv2d(dim, inner, 1, bias=False)
        self.feat_kv = nn.Conv2d(dim, 2 * inner, 1, bias=False)
        self.latent_q = nn.Linear(inner, inner, bias=False)
        self.latent_kv = nn.Linear(inner, 2 * inner, bias=False)
        self.out = nn.Conv2d(inner, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), layer_scale))
        self.head = nn.Sequential(nn.LayerNorm(inner), nn.Linear(inner, num_classes))

    def forward(self, x, probs):
        b, _, h, w = x.shape
        weights = F.softmax(self.group_proj(probs) / self.temperature, dim=-1)
        z = x.mean((2, 3))
        latents = torch.einsum("bg,gmd->bmd", weights, self.bank) + self.context(z).unsqueeze(1)

        y = self.norm(x)
        k, v = self.feat_kv(y).flatten(2).transpose(1, 2).chunk(2, dim=-1)
        latents = latents + sparse_attention(self.latent_q(latents), k, v, self.heads, self.topk_tokens)

        k, v = self.latent_kv(latents).chunk(2, dim=-1)
        q = self.feat_q(y).flatten(2).transpose(1, 2)
        refined = sparse_attention(q, k, v, self.heads, self.topk).transpose(1, 2).reshape(b, -1, h, w)
        return x + self.gamma * self.out(refined), self.head(latents.mean(1))


class UncertaintyRouter(nn.Module):
    def __init__(self, policy="dynamic", momentum=0.99):
        super().__init__()
        self.policy = policy
        self.momentum = momentum
        self.random_rate = 0.0
        self.register_buffer("tau_entropy", torch.tensor(0.0))
        self.register_buffer("tau_margin", torch.tensor(0.0))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, probs, targets=None):
        n = probs.shape[0]
        if self.policy == "always":
            return torch.ones(n, dtype=torch.bool, device=probs.device)
        if self.policy == "never":
            return torch.zeros(n, dtype=torch.bool, device=probs.device)
        if self.policy == "random":
            return torch.rand(n, device=probs.device) < self.random_rate

        entropy, margin = uncertainty(probs)
        if self.training and targets is not None:
            self.update(entropy, margin, probs.argmax(-1) == targets)
        return (entropy >= self.tau_entropy) | (margin <= self.tau_margin)

    @torch.no_grad()
    def update(self, entropy, margin, correct):
        if correct.all() or not correct.any():
            return
        target_entropy = (entropy[correct].mean() + entropy[~correct].mean()) / 2
        target_margin = (margin[correct].mean() + margin[~correct].mean()) / 2
        if not self.initialized:
            self.tau_entropy.copy_(target_entropy)
            self.tau_margin.copy_(target_margin)
            self.initialized.fill_(True)
        else:
            self.tau_entropy.lerp_(target_entropy, 1 - self.momentum)
            self.tau_margin.lerp_(target_margin, 1 - self.momentum)


class Stage(nn.Module):
    def __init__(self, dim, num_classes, heads, latents, drop_paths, mixing, attention, policy, window, shift):
        super().__init__()
        self.blocks = nn.Sequential(*(ConvBlock(dim, p) for p in drop_paths))
        self.mixer = WindowAttention(dim, heads, window=window, shift=shift) if mixing else nn.Identity()
        self.attention = None
        self.aux_head = None
        self.router = None
        if attention == "doa":
            self.attention = DecisionOrientedAttention(dim, num_classes, heads, latents=latents)
            self.aux_head = nn.Linear(dim, num_classes)
            self.router = UncertaintyRouter(policy)
        elif attention == "aux":
            self.aux_head = nn.Linear(dim, num_classes)
        elif attention == "se":
            self.attention = SqueezeExcitation(dim)
        elif attention == "cbam":
            self.attention = CBAM(dim)
        elif attention == "linear":
            self.attention = LinearAttention(dim, heads)

    def forward(self, x, targets=None):
        x = self.mixer(self.blocks(x))
        if self.router is None and self.aux_head is not None:
            aux = self.aux_head(x.mean((2, 3)))
            return x, {"aux": aux, "routed": torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)}
        if self.router is None:
            return (x if self.attention is None else self.attention(x)), None

        aux = self.aux_head(x.mean((2, 3)))
        probs = aux.float().softmax(-1)
        routed = self.router(probs.detach(), targets)
        out = {"aux": aux, "routed": routed}
        if routed.any():
            index = routed.nonzero().squeeze(1)
            refined, out["cog"] = self.attention(x[index], probs[index])
            x = x.index_copy(0, index, refined.to(x.dtype))
            out["index"] = index
        return x, out


class DAHANet(nn.Module):
    def __init__(self, num_classes, variant="dahanet", in_chans=3, stem_stride=1, widths=(96, 192, 320, 512),
                 depths=(2, 3, 6, 2), heads=(2, 3, 5, 8), latents=(12, 16, 24, 32), window=4, drop_path=0.1):
        super().__init__()
        spec = VARIANTS[variant]
        rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        self.stem = Stem(in_chans, widths[0], stem_stride)
        self.downsamples = nn.ModuleList(conv_bn_act(widths[i], widths[i + 1], 2) for i in range(len(widths) - 1))
        self.stages = nn.ModuleList()
        for i, dim in enumerate(widths):
            self.stages.append(Stage(
                dim, num_classes, heads[i], latents[i],
                drop_paths=rates[sum(depths[:i]):sum(depths[:i + 1])],
                mixing=spec["mixing"],
                attention=spec["attention"],
                policy=spec.get("policy", "dynamic"),
                window=window,
                shift=window // 2 if i % 2 else 0,
            ))
        self.head = nn.Linear(widths[-1], num_classes)

    def forward(self, x, targets=None):
        x = self.stem(x)
        outputs = []
        for i, stage in enumerate(self.stages):
            if i:
                x = self.downsamples[i - 1](x)
            x, out = stage(x, targets)
            if out is not None:
                outputs.append(out)
        return self.head(x.mean((2, 3))), outputs

    @property
    def routers(self):
        return [stage.router for stage in self.stages if stage.router is not None]

    def set_policy(self, policy, random_rate=0.0):
        for router in self.routers:
            router.policy = policy
            router.random_rate = random_rate


class Baseline(nn.Module):
    def __init__(self, name, num_classes, in_chans=3, stem_stride=1):
        super().__init__()
        if name in TORCHVISION_BASELINES:
            self.net = TORCHVISION_BASELINES[name](num_classes=num_classes)
        else:
            self.net = timm.create_model(name, pretrained=False, num_classes=num_classes, in_chans=in_chans)
        remove_early_downsampling(self.net, int(math.log2(4 // stem_stride)))
        self.routers = []

    def forward(self, x, targets=None):
        return self.net(x), []


def remove_early_downsampling(net, count):
    for name, module in list(net.named_modules()):
        if count == 0:
            return
        if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
            module.stride = (1, 1)
            count -= 1
        elif isinstance(module, nn.MaxPool2d):
            parent, _, attr = name.rpartition(".")
            setattr(net.get_submodule(parent), attr, nn.Identity())
            count -= 1


def build_model(name, num_classes, in_chans=3, stem_stride=1):
    if name in VARIANTS:
        return DAHANet(num_classes, name, in_chans=in_chans, stem_stride=stem_stride)
    if name in SIZES:
        variant, size = SIZES[name]
        return DAHANet(num_classes, variant, in_chans=in_chans, stem_stride=stem_stride, **size)
    return Baseline(name, num_classes, in_chans=in_chans, stem_stride=stem_stride)
