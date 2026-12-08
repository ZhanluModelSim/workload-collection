"""Pure PyTorch pi0 architecture and executable validation, version 1.1.0.

All model/configuration/inference/test code lives in this file. No transformers,
JAX, einops, downloads or pretrained weights are required at runtime.

Examples (run from this directory):
  python model.py describe --output parameter_report.json
  python model.py test --device cuda --output test_results.json
  python model.py infer --config tiny --views 16 --text-length 200 --batch-size 2
  python model.py infer --config tiny --device cuda --dtype bfloat16

Architecture source: Physical-Intelligence/openpi, revision
215abfb217dbac7d5f1273282331b9b1866c0479 (see references/sources.json).
This is a research reference implementation, not an official weight-key port.
6.6b/9.9b use the user's s4b_infer_variants design (29/50 layers, wider
streams, independent GQA and vision geometry). 9.9b is the retained config
name for that reference's VLA-10B geometry, not a claim of exactly 9.9B.
The user approved explicit per-layer prefix KV projections where geometries
differ. Their parameters are separately reported. See references/sources.json.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__version__ = "1.1.0"
SOURCE_REVISION = "215abfb217dbac7d5f1273282331b9b1866c0479"


@dataclass(frozen=True)
class Config:
    name: str = "3.3b"
    vocab_size: int = 257152
    width: int = 2048
    action_width: int = 1024
    depth: int = 18
    mlp_dim: int = 16384
    action_mlp_dim: int = 4096
    heads: int = 8
    kv_heads: int = 1
    head_dim: int = 256
    action_heads: int = 8
    action_kv_heads: int = 1
    action_head_dim: int = 256
    vision_width: int = 1152
    vision_depth: int = 27
    vision_mlp: int = 4304
    vision_heads: int = 16
    image_size: int = 224
    patch_size: int = 14
    action_dim: int = 32
    horizon: int = 50
    max_views: int = 16
    max_text: int = 200
    reference_label: str = "OpenPI pi0"

    @property
    def image_tokens(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    def validate(self):
        if self.image_size % self.patch_size or self.head_dim % 2 or self.action_head_dim % 2:
            raise ValueError("Image must be patch-divisible; RoPE head_dim must be even")
        if self.heads % self.kv_heads or self.action_heads % self.action_kv_heads or self.vision_width % self.vision_heads:
            raise ValueError("Invalid attention head configuration")
        if self.action_width % 2 or self.horizon != 50:
            raise ValueError("Even time-embedding width and horizon=50 are required")

    @property
    def shared_attention_geometry(self) -> bool:
        return (self.heads, self.kv_heads, self.head_dim) == (
            self.action_heads, self.action_kv_heads, self.action_head_dim)


def get_config(name: str) -> Config:
    # Reference: s4b_infer_variants.html plus its source/config snapshots.
    # Depths pair layers, while stream widths/GQA/FFN/vision all scale together.
    base = Config()
    wide = replace(base, width=3072, action_width=1536, mlp_dim=12288,
                   action_mlp_dim=6144, heads=12, kv_heads=4, head_dim=256,
                   action_heads=12, action_kv_heads=3, action_head_dim=128,
                   vocab_size=262144, vision_width=1408, vision_mlp=6144,
                   reference_label="s4b VLA-10B")
    configs = {"3.3b": base, "6.6b": replace(wide, name="6.6b", depth=29, reference_label="s4b VLA-6.6B"),
               "9.9b": replace(wide, name="9.9b", depth=50),
               "tiny": replace(base, name="tiny", vocab_size=512, width=64,
                               action_width=32, depth=2, mlp_dim=128,
                               action_mlp_dim=64, heads=4, head_dim=16,
                               action_heads=4, action_head_dim=16,
                               vision_width=32, vision_depth=2, vision_mlp=64,
                               vision_heads=4),
               "tiny_reference": replace(wide, name="tiny_reference", vocab_size=512,
                               width=96, action_width=48, depth=2, mlp_dim=384,
                               action_mlp_dim=192, head_dim=8, action_head_dim=4,
                               vision_width=44, vision_depth=2, vision_mlp=192,
                               vision_heads=4, reference_label="width-reduced s4b geometry; 12Q/4KV vs 12Q/3KV")}
    if name not in configs:
        raise ValueError(f"Unknown config {name!r}; choose {tuple(configs)}")
    configs[name].validate()
    return configs[name]


class RMSNorm(nn.Module):
    """Gemma's zero-initialized offset scale, with float32 statistics."""
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return (y * (1 + self.scale.float())).to(x.dtype)


def rope(x: Tensor, positions: Tensor) -> Tensor:
    """Half-split RoPE on [B, heads, L, D], matching OpenPI Gemma."""
    dim = x.shape[-1]
    freq = 10000.0 ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angle = positions.float()[:, None, :, None] * freq
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * angle.cos() - b * angle.sin(),
                      b * angle.cos() + a * angle.sin()), -1).to(x.dtype)


def time_embedding(t: Tensor, width: int) -> Tensor:
    periods = 0.004 * (4.0 / 0.004) ** torch.linspace(0, 1, width // 2, device=t.device)
    angle = t.float()[:, None] * (2 * math.pi) / periods
    return torch.cat((angle.sin(), angle.cos()), -1)


class VisionBlock(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        d = c.vision_width
        self.heads = c.vision_heads
        self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, c.vision_mlp), nn.Linear(c.vision_mlp, d)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class SigLIP(nn.Module):
    """So400m/14, unpooled 16x16 patch features, one shared encoder for all views."""
    def __init__(self, c: Config):
        super().__init__()
        self.patch = nn.Conv2d(3, c.vision_width, c.patch_size, stride=c.patch_size)
        self.position = nn.Parameter(torch.zeros(1, c.image_tokens, c.vision_width))
        self.blocks = nn.ModuleList([VisionBlock(c) for _ in range(c.vision_depth)])
        self.norm = nn.LayerNorm(c.vision_width, eps=1e-6)
        self.project = nn.Linear(c.vision_width, c.width)

    def forward(self, images: Tensor) -> Tensor:
        b, views, channels, height, width = images.shape
        x = self.patch(images.reshape(b * views, channels, height, width)).flatten(2).transpose(1, 2)
        x = x + self.position.to(x.dtype)
        for block in self.blocks:
            x = block(x)
        return self.project(self.norm(x)).reshape(b, views * x.shape[1], -1)


class GemmaExpert(nn.Module):
    """Separate stream weights with independently specified attention geometry."""
    def __init__(self, width: int, mlp: int, c: Config):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = c.heads, c.kv_heads, c.head_dim
        self.norm1, self.norm2 = RMSNorm(width), RMSNorm(width)
        self.q = nn.Linear(width, c.heads * c.head_dim, bias=False)
        self.kv = nn.Linear(width, 2 * c.kv_heads * c.head_dim, bias=False)
        self.out = nn.Linear(c.heads * c.head_dim, width, bias=False)
        self.gate, self.up = nn.Linear(width, mlp, bias=False), nn.Linear(width, mlp, bias=False)
        self.down = nn.Linear(mlp, width, bias=False)

    def qkv(self, x: Tensor, pos: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.project_qkv(self.norm1(x), pos)

    def project_qkv(self, x: Tensor, pos: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project an already normalized input; also used by prefix adaptation."""
        b, n, _ = x.shape
        q = self.q(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(b, n, 2, self.kv_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return rope(q, pos), rope(k, pos), v

    def finish(self, x: Tensor, attention: Tensor) -> Tensor:
        b, n, _ = x.shape
        x = x + self.out(attention.transpose(1, 2).reshape(b, n, -1))
        y = self.norm2(x)
        # Gemma-1 uses GEGLU (not SwiGLU).
        return x + self.down(F.gelu(self.gate(y), approximate="tanh") * self.up(y))


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    # repeat_interleave is a pure torch portable MQA fallback, also on CPU.
    repeat = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, 1),
                                         v.repeat_interleave(repeat, 1), mask[:, None])


@dataclass
class PrefixCache:
    layers: list[tuple[Tensor, Tensor]]
    valid: Tensor


class Pi0(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        c.validate()
        self.config = c
        self.vision = SigLIP(c)
        self.embedding = nn.Embedding(c.vocab_size, c.width)
        self.vlm = nn.ModuleList([GemmaExpert(c.width, c.mlp_dim, c) for _ in range(c.depth)])
        action_c = replace(c, heads=c.action_heads, kv_heads=c.action_kv_heads,
                           head_dim=c.action_head_dim)
        self.action = nn.ModuleList([GemmaExpert(c.action_width, c.action_mlp_dim, action_c) for _ in range(c.depth)])
        # The workload reference does not specify how 4*256 KV can interface
        # with 3*128 KV. User-approved resolution: project normalized prefix
        # hidden states directly to the action geometry once per prefix layer.
        self.prefix_kv = nn.ModuleList([
            nn.Linear(c.width, 2 * c.action_kv_heads * c.action_head_dim, bias=False)
            for _ in range(c.depth)
        ]) if not c.shared_attention_geometry else nn.ModuleList()
        self.vlm_norm, self.action_norm = RMSNorm(c.width), RMSNorm(c.action_width)
        self.state_in = nn.Linear(c.action_dim, c.action_width)
        self.action_in = nn.Linear(c.action_dim, c.action_width)
        self.time_in = nn.Linear(2 * c.action_width, c.action_width)
        self.time_out = nn.Linear(c.action_width, c.action_width)
        self.action_out = nn.Linear(c.action_width, c.action_dim)

    def validate_inputs(self, images, text, state, text_mask=None, view_mask=None):
        c = self.config
        if images.ndim != 5 or tuple(images.shape[2:]) != (3, c.image_size, c.image_size):
            raise ValueError("images must have shape [B,V,3,image_size,image_size], normalized to [-1,1]")
        b, v = images.shape[:2]
        if not 3 <= v <= c.max_views or text.ndim != 2 or text.shape[0] != b:
            raise ValueError("Need 3..16 views and text [B,T]")
        if not 100 <= text.shape[1] <= c.max_text or state.shape != (b, c.action_dim):
            raise ValueError("Text length must be 100..200 and state [B,action_dim]")
        if text_mask is None:
            text_mask = torch.ones_like(text, dtype=torch.bool)
        if view_mask is None:
            view_mask = torch.ones(b, v, dtype=torch.bool, device=images.device)
        if text_mask.shape != text.shape or view_mask.shape != (b, v):
            raise ValueError("Invalid padding mask shapes")
        if text_mask.dtype != torch.bool or view_mask.dtype != torch.bool:
            raise ValueError("Padding masks must be boolean")
        return text_mask, view_mask

    def embed_prefix(self, images, text, state, text_mask=None, view_mask=None):
        text_mask, view_mask = self.validate_inputs(images, text, state, text_mask, view_mask)
        visual = self.vision(images)
        # Gemma embedding scaling is part of the upstream architecture.
        x = torch.cat((visual, self.embedding(text) * math.sqrt(self.config.width)), 1)
        valid = torch.cat((view_mask.repeat_interleave(self.config.image_tokens, 1), text_mask), 1)
        return x, valid

    def prefill(self, images, text, state, text_mask=None, view_mask=None) -> PrefixCache:
        x, valid = self.embed_prefix(images, text, state, text_mask, view_mask)
        positions = valid.long().cumsum(1) - 1
        mask = valid[:, :, None] & valid[:, None, :]
        layers = []
        for index, block in enumerate(self.vlm):
            normalized = block.norm1(x)
            q, k, v = block.project_qkv(normalized, positions)
            layers.append(self.action_prefix_kv(index, normalized, positions, k, v))
            x = block.finish(x, attention(q, k, v, mask))
        return PrefixCache(layers, valid)

    def action_prefix_kv(self, index, normalized, positions, vlm_k, vlm_v):
        """Reusable prefix K/V in the action expert's own GQA/RoPE space."""
        c = self.config
        if c.shared_attention_geometry:
            return vlm_k, vlm_v
        b, n, _ = normalized.shape
        k, v = self.prefix_kv[index](normalized).view(
            b, n, 2, c.action_kv_heads, c.action_head_dim).permute(2, 0, 3, 1, 4)
        return rope(k, positions), v

    def embed_suffix(self, state, actions, t):
        c = self.config
        if actions.shape != (state.shape[0], c.horizon, c.action_dim) or t.shape != (state.shape[0],):
            raise ValueError("actions [B,50,action_dim] and timestep [B] required")
        a = self.action_in(actions)
        te = time_embedding(t, c.action_width).to(a.dtype)[:, None].expand(-1, c.horizon, -1)
        a = self.time_out(F.silu(self.time_in(torch.cat((a, te), -1))))
        return torch.cat((self.state_in(state)[:, None], a), 1)

    @staticmethod
    def suffix_mask(b: int, n: int, device) -> Tensor:
        # State is its own block: state cannot see actions; all 50 actions see
        # state and each other. This is OpenPI's [True, True, False, ...] mask.
        mask = torch.ones(b, n, n, dtype=torch.bool, device=device)
        mask[:, 0, 1:] = False
        return mask

    def velocity(self, cache: PrefixCache, state: Tensor, actions: Tensor, t: Tensor) -> Tensor:
        x = self.embed_suffix(state, actions, t)
        b, n, _ = x.shape
        pos = cache.valid.sum(1)[:, None] + torch.arange(n, device=x.device)
        mask = torch.cat((cache.valid[:, None].expand(-1, n, -1), self.suffix_mask(b, n, x.device)), -1)
        for block, (pk, pv) in zip(self.action, cache.layers):
            q, k, v = block.qkv(x, pos)
            x = block.finish(x, attention(q, torch.cat((pk, k), 2), torch.cat((pv, v), 2), mask))
        return self.action_out(self.action_norm(x[:, -self.config.horizon:]))

    def velocity_joint(self, images, text, state, actions, t, text_mask=None, view_mask=None):
        """Uncached blockwise joint forward: independent oracle for cache tests."""
        p, valid = self.embed_prefix(images, text, state, text_mask, view_mask)
        a = self.embed_suffix(state, actions, t)
        b, n, _ = a.shape
        ppos = valid.long().cumsum(1) - 1
        apos = valid.sum(1)[:, None] + torch.arange(n, device=a.device)
        pmask = valid[:, :, None] & valid[:, None, :]
        amask = torch.cat((valid[:, None].expand(-1, n, -1), self.suffix_mask(b, n, p.device)), -1)
        # Separate query spaces are necessary when the two streams have
        # different head dimensions. Both streams still update layer by layer.
        for index, (pb, ab) in enumerate(zip(self.vlm, self.action)):
            normalized = pb.norm1(p)
            pq, pk, pv = pb.project_qkv(normalized, ppos)
            aq, ak, av = ab.qkv(a, apos)
            apk, apv = self.action_prefix_kv(index, normalized, ppos, pk, pv)
            pout = attention(pq, pk, pv, pmask)
            aout = attention(aq, torch.cat((apk, ak), 2), torch.cat((apv, av), 2), amask)
            p, a = pb.finish(p, pout), ab.finish(a, aout)
        return self.action_out(self.action_norm(a[:, -self.config.horizon:]))

    @torch.inference_mode()
    def sample_actions(self, images, text, state, *, text_mask=None, view_mask=None,
                       num_steps=10, noise=None, generator=None, use_cache=True):
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        if self.training:
            raise RuntimeError("Call model.eval() before inference")
        c, b = self.config, state.shape[0]
        if noise is None:
            noise = torch.randn(b, c.horizon, c.action_dim, device=state.device,
                                dtype=state.dtype, generator=generator)
        if noise.shape != (b, c.horizon, c.action_dim):
            raise ValueError("Invalid initial noise shape")
        x = noise.clone()
        cache = self.prefill(images, text, state, text_mask, view_mask) if use_cache else None
        # Upstream code convention: t=1 is noise, t=0 is data; negative Euler dt.
        for step in range(num_steps):
            t = torch.full((b,), 1 - step / num_steps, device=x.device, dtype=torch.float32)
            v = self.velocity(cache, state, x, t) if use_cache else self.velocity_joint(
                images, text, state, x, t, text_mask, view_mask)
            x = x - v / num_steps
        return x


def checked_sample_actions(model, *inputs, **kwargs):
    """Conformance test: require ten actual velocity evaluations and one prefix.

    Invoke the real sampler; count module executions rather than trusting the
    requested step count or merely writing 10 into the report.
    """
    if kwargs.get("num_steps", 10) != 10:
        raise AssertionError("Official-conformance tests require ten Euler steps")
    counts = {"prefix_prefills": 0, "velocity_predictions": 0, "prefix_kv_projections": 0}
    def prefix_hook(*args):
        counts["prefix_prefills"] += 1
    def velocity_hook(*args):
        counts["velocity_predictions"] += 1
    def projection_hook(*args):
        counts["prefix_kv_projections"] += 1
    handles = [model.vision.register_forward_hook(prefix_hook),
               model.action_out.register_forward_hook(velocity_hook)]
    handles += [projection.register_forward_hook(projection_hook) for projection in model.prefix_kv]
    try:
        actions = model.sample_actions(*inputs, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    assert counts == {"prefix_prefills": 1, "velocity_predictions": 10,
                      "prefix_kv_projections": len(model.prefix_kv)}, counts
    return actions, counts


def parameter_report(c: Config) -> dict:
    # This instantiates every real nn.Parameter shape without allocating storage.
    with torch.device("meta"):
        model = Pi0(c)
    groups = {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()}
    count = sum(p.numel() for p in model.parameters())
    return {"config": asdict(c), "parameters": count, "billions": count / 1e9,
            "groups": groups, "weights_bf16_gib": count * 2 / 2**30,
            "prefix_kv_projection_parameters": groups["prefix_kv"],
            "parameters_without_prefix_kv_projection": count - groups["prefix_kv"],
            "reference_label": c.reference_label,
            "reference_reported_billions": {"6.6b": 6.5689, "9.9b": 10.1942}.get(c.name),
            "implementation_scope": "reference stream/vision geometry; retained pi0 state and time MLP; explicit prefix KV bridge counted separately",
            "prefix_tokens_range": [3 * c.image_tokens + 100, 16 * c.image_tokens + 200],
            "joint_tokens_range": [3 * c.image_tokens + 151, 16 * c.image_tokens + 251],
            "validation": "meta shapes only; no full-size numerical inference"}


def build_model(c, device="cpu", dtype=torch.float32):
    """Allocate directly in the requested dtype/device, avoiding FP32 staging."""
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            return Pi0(c)
    finally:
        torch.set_default_dtype(old_dtype)


def dummy_inputs(c: Config, batch: int, views: int, text_length: int, device, dtype=torch.float32):
    return (torch.rand(batch, views, 3, c.image_size, c.image_size, device=device, dtype=dtype) * 2 - 1,
            torch.randint(0, c.vocab_size, (batch, text_length), device=device),
            torch.randn(batch, c.action_dim, device=device, dtype=dtype))


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, data):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def environment():
    return {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "implementation_version": __version__, "upstream_revision": SOURCE_REVISION}


def run_reference_geometry_tests(device):
    """Numerically exercise the new heterogeneous-GQA path at tiny widths."""
    c = get_config("tiny_reference")
    model = Pi0(c).to(device).eval()
    records = []
    with torch.inference_mode():
        for b, views, length in ((1, 3, 100), (2, 3, 200), (1, 16, 100), (2, 16, 200)):
            inputs = dummy_inputs(c, b, views, length, device)
            sync(device)
            start = time.perf_counter()
            actions, counts = checked_sample_actions(model, *inputs)
            sync(device)
            assert actions.shape == (b, 50, c.action_dim) and torch.isfinite(actions).all()
            records.append({"config": c.name, "batch": b, "views": views, "text_tokens": length,
                            "prefix_tokens": views * c.image_tokens + length,
                            "output_shape": list(actions.shape), "euler_steps": 10,
                            "observed_calls": counts, "seconds": time.perf_counter() - start})
        images, text, state = dummy_inputs(c, 2, 3, 100, device)
        text_mask = torch.ones_like(text, dtype=torch.bool)
        text_mask[0, -11:] = False
        view_mask = torch.ones(2, 3, device=device, dtype=torch.bool)
        view_mask[0, 1] = False
        noise = torch.randn(2, 50, c.action_dim, device=device)
        t = torch.tensor([0.3, 0.7], device=device)
        cache = model.prefill(images, text, state, text_mask, view_mask)
        shape = (2, c.action_kv_heads, 3 * c.image_tokens + 100, c.action_head_dim)
        assert all(tuple(k.shape) == shape and tuple(v.shape) == shape for k, v in cache.layers)
        cached = model.velocity(cache, state, noise, t)
        joint = model.velocity_joint(images, text, state, noise, t, text_mask, view_mask)
        torch.testing.assert_close(cached, joint, atol=3e-5, rtol=3e-5)
        actions, _ = checked_sample_actions(model, images, text, state, noise=noise,
                                          text_mask=text_mask, view_mask=view_mask)
        singles = torch.cat([model.sample_actions(images[i:i+1], text[i:i+1], state[i:i+1],
                            noise=noise[i:i+1], text_mask=text_mask[i:i+1],
                            view_mask=view_mask[i:i+1]) for i in range(2)])
        torch.testing.assert_close(actions, singles, atol=3e-5, rtol=3e-5)
        uncached = model.sample_actions(images, text, state, noise=noise, use_cache=False,
                                       text_mask=text_mask, view_mask=view_mask)
        torch.testing.assert_close(actions, uncached, atol=3e-5, rtol=3e-5)
        changed_images, changed_text = images.clone(), text.clone()
        changed_images[0, 1] = 99
        changed_text[0, -11:] = (changed_text[0, -11:] + 17) % c.vocab_size
        masked = model.sample_actions(changed_images, changed_text, state, noise=noise,
                                      text_mask=text_mask, view_mask=view_mask)
        torch.testing.assert_close(actions, masked, atol=3e-5, rtol=3e-5)
    model.train()
    inputs = dummy_inputs(c, 1, 3, 100, device)
    target = torch.randn(1, 50, c.action_dim, device=device)
    noise = torch.randn_like(target)
    velocity = model.velocity(model.prefill(*inputs), inputs[2], 0.6 * noise + 0.4 * target,
                              torch.tensor([0.6], device=device))
    loss = F.mse_loss(velocity, noise - target)
    loss.backward()
    gradients = [layer.weight.grad.abs().sum().item() for layer in model.prefix_kv]
    assert all(math.isfinite(g) and g > 0 for g in gradients)
    assert model.vision.patch.weight.grad is not None and model.vision.patch.weight.grad.abs().sum() > 0
    return records, {"status": "passed", "config": asdict(c), "action_cache_shape": list(shape),
                     "cached_joint_max_abs": (cached - joint).abs().max().item(),
                     "batch_single_max_abs": (actions - singles).abs().max().item(),
                     "euler_cached_joint_max_abs": (actions - uncached).abs().max().item(),
                     "padding_invariance": True, "prefix_kv_gradient_abs_sums": gradients,
                     "backprop_to_vision": True, "consistency_test_euler_steps": 10}


def run_tests(device="cpu") -> dict:
    torch.manual_seed(20261024)
    torch.set_num_threads(4)
    c = get_config("tiny")
    model = Pi0(c).to(device).eval()
    records = []
    # Every view count 3..16, both text endpoints and batch 1/2; retain original
    # 224x224 resolution and 256 tokens per view even for the small test model.
    cases = [(b, v, t) for v in range(3, 17) for t in (100, 200) for b in (1, 2)]
    cases.append((2, 8, 150))
    with torch.inference_mode():
        for b, views, length in cases:
            images, text, state = dummy_inputs(c, b, views, length, device)
            sync(device)
            start = time.perf_counter()
            out, step_counts = checked_sample_actions(model, images, text, state)
            sync(device)
            assert out.shape == (b, 50, 32) and torch.isfinite(out).all()
            records.append({"config": c.name, "batch": b, "views": views, "text_tokens": length,
                            "prefix_tokens": views * c.image_tokens + length,
                            "output_shape": list(out.shape), "euler_steps": step_counts["velocity_predictions"],
                            "observed_calls": step_counts,
                            "seconds": time.perf_counter() - start})
        images, text, state = dummy_inputs(c, 2, 3, 100, device)
        text_mask = torch.ones_like(text, dtype=torch.bool)
        text_mask[0, -13:] = False
        view_mask = torch.ones(2, 3, device=device, dtype=torch.bool)
        view_mask[0, 1] = False
        x = torch.randn(2, 50, 32, device=device)
        t = torch.tensor([0.2, 0.8], device=device)
        cache = model.prefill(images, text, state, text_mask, view_mask)
        cached = model.velocity(cache, state, x, t)
        joint = model.velocity_joint(images, text, state, x, t, text_mask, view_mask)
        torch.testing.assert_close(cached, joint, atol=3e-5, rtol=3e-5)
        # Check that padding content cannot affect actions, including compact RoPE positions.
        changed_images, changed_text = images.clone(), text.clone()
        changed_images[0, 1] = 99
        changed_text[0, -13:] = (changed_text[0, -13:] + 17) % c.vocab_size
        padcache = model.prefill(changed_images, changed_text, state, text_mask, view_mask)
        torch.testing.assert_close(cached, model.velocity(padcache, state, x, t), atol=3e-5, rtol=3e-5)
        noise = torch.randn_like(x)
        batched = model.sample_actions(images, text, state, noise=noise, num_steps=10,
                                       text_mask=text_mask, view_mask=view_mask)
        singles = torch.cat([model.sample_actions(images[i:i+1], text[i:i+1], state[i:i+1],
                            text_mask=text_mask[i:i+1], view_mask=view_mask[i:i+1],
                            noise=noise[i:i+1], num_steps=10) for i in range(2)])
        torch.testing.assert_close(batched, singles, atol=3e-5, rtol=3e-5)
        uncached = model.sample_actions(images, text, state, noise=noise, num_steps=10,
                         text_mask=text_mask, view_mask=view_mask, use_cache=False)
        torch.testing.assert_close(batched, uncached, atol=3e-5, rtol=3e-5)
        # Cache is per call, never mutated or extended by denoising steps.
        cache_copy = [(k.clone(), v.clone()) for k, v in cache.layers]
        model.velocity(cache, state, x, t)
        assert all(torch.equal(k, a) and torch.equal(v, b) for (k, v), (a, b) in zip(cache.layers, cache_copy))
        # State token must not attend to action tokens.
        assert not model.suffix_mask(1, 51, device)[0, 0, 1:].any()
        repeated = model.sample_actions(images, text, state, noise=noise, num_steps=10,
                         text_mask=text_mask, view_mask=view_mask)
        torch.testing.assert_close(batched, repeated, atol=0, rtol=0)
        default_ten, default_counts = checked_sample_actions(model, images, text, state, noise=noise)
        assert torch.isfinite(default_ten).all()
    # Gradient through the same cached prefix path is available for future finetuning.
    model.train()
    small_images, small_text, small_state = dummy_inputs(c, 1, 3, 100, device)
    target = torch.randn(1, 50, c.action_dim, device=device)
    noise = torch.randn_like(target)
    t = torch.tensor([0.6], device=device)
    prediction = model.velocity(model.prefill(small_images, small_text, small_state),
                                small_state, 0.6 * noise + 0.4 * target, t)
    loss = F.mse_loss(prediction, noise - target)
    loss.backward()
    assert model.vision.patch.weight.grad is not None and torch.isfinite(model.vision.patch.weight.grad).all()
    assert model.action_out.weight.grad.abs().sum() > 0
    geometry_cases, geometry_checks = run_reference_geometry_tests(device)
    return {"status": "passed", "environment": environment(), "device": str(device),
            "tested_config": asdict(c), "matrix_cases": len(records), "cases": records,
            "geometry_cases": geometry_cases, "geometry_checks": geometry_checks,
            "checks": {"cached_joint_max_abs": (cached - joint).abs().max().item(),
                       "batch_single_max_abs": (batched - singles).abs().max().item(),
                       "euler_cached_joint_max_abs": (batched - uncached).abs().max().item(),
                       "padding_invariance": True, "cache_immutable": True,
                       "fixed_noise_reproducible": True, "default_10_steps": True,
                       "observed_default_calls": default_counts, "consistency_test_euler_steps": 10,
                       "backprop_to_vision": True, "flow_loss": loss.item()},
            "large_models": [parameter_report(get_config(n)) for n in ("3.3b", "6.6b", "9.9b")]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("describe", "infer", "test"))
    parser.add_argument("--config", default="tiny", choices=("tiny", "tiny_reference", "3.3b", "6.6b", "9.9b"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--text-length", type=int, default=100)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.command == "describe":
        result = {"environment": environment(), "configs": [parameter_report(get_config(n))
                  for n in ("tiny", "tiny_reference", "3.3b", "6.6b", "9.9b")]}
    elif args.command == "test":
        result = run_tests(args.device)
    else:
        torch.manual_seed(42)
        c, dtype = get_config(args.config), getattr(torch, args.dtype)
        model = build_model(c, args.device, dtype).eval()
        inputs = dummy_inputs(c, args.batch_size, args.views, args.text_length, args.device, dtype)
        sync(args.device)
        start = time.perf_counter()
        out = model.sample_actions(*inputs, num_steps=args.num_steps)
        sync(args.device)
        result = {"environment": environment(), "config": asdict(c), "shape": list(out.shape),
                  "finite": torch.isfinite(out).all().item(), "seconds": time.perf_counter() - start,
                  "num_steps": args.num_steps, "action_example": out[0, 0].float().tolist()}
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "geometry_cases", "large_models", "configs")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
