"""DeepSeek-derived Mixture-of-Transformers VLA, pure torch, version 1.0.0-mot.

Self-contained configs, CED/CSA2/mHC/MoE/Engram/ViT, layer-paired MoT, distillation,
flow-matching training, batched sampling, checkpoint IO, CLI, and tests.

  python model.py describe --output parameter_report.json
  python model.py train --device cuda --steps 5 --checkpoint artifacts/student.pt
  python model.py infer --device cuda --checkpoint artifacts/student.pt --batch-size 2 --views 16 --text-length 200
  python model.py test --device cuda --output test_results.json

Reference: deepseek-ai/DeepSeek-V4.1-Flash revision
314113f8a7dadb388215396ba5fbee2c610a04d6; pinned originals in ../references/.
The 300B model is a PROPOSED STUDENT, not a released or already-distilled
checkpoint. Tiny random teachers verify the mechanics only. This float32/bf16
reference uses torch gather/einsum, not the official FP4/FP8 or Triton kernels.
Raw token hashes replace the original tokenizer-compressed Engram hashes.
Short contexts here need no YaRN extrapolation. DSpark and text generation are
omitted: the VLA emits all 50 actions in parallel through flow matching.

MoT adaptation (not an official DeepSeek robot policy): every VLM layer pairs
with an action expert. Prefix queries retain native CSA2; action queries read
that SAME layer's native uncompressed KV plus action/state KV in ONE softmax.
Prefix tokens never see actions. There is no final-hidden memory adapter and
no separate cross-attention sublayer. Prefix KV can be cached for ten steps.
The two streams share heads/head_dim/RoPE but have independent weights/widths.
All implementation code is in this file; no import from the sibling model.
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

__version__ = "1.0.0-mot"
CHECKPOINT_VERSION = "mot-1.0.0"
ARCHITECTURE = "deepseek-layer-paired-mot"
SOURCE_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"


@dataclass(frozen=True)
class Config:
    name: str = "student300b"
    vocab_size: int = 129280
    width: int = 5120
    layers: int = 40
    encoder_layers: int = 20
    heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_rank: int = 1280
    o_rank: int = 1024
    o_groups: int = 8
    experts: int = 224
    topk: int = 6
    expert_dim: int = 2048
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    window: int = 128
    compress_ratios: tuple[int, ...] = (0, 0) + (2,) * 18 + (1,) * 20
    kv_sources: tuple[int, ...] = (2, 8, 14, 20)
    index_sources: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 512
    candidate_source: int = 20
    candidate_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    sinkhorn_iters: int = 20
    eps: float = 1e-6  # fp32 reference stabilization; teacher uses 1e-20.
    engram_layers: tuple[int, ...] = (1, 14)
    engram_buckets: int = 786433  # per (n-gram,head), calibrated below for 300B
    engram_heads: int = 8
    engram_dim: int = 256
    engram_max_ngram: int = 4
    vision_width: int = 1024
    vision_layers: int = 32
    vision_heads: int = 16
    vision_mlp: int = 2816
    patch_size: int = 14
    downsample: int = 3
    image_size: int = 546  # >= teacher minimum pixels; divisible by 14*3.
    action_width: int = 1024
    action_layers: int = 40
    action_q_rank: int = 256
    action_o_rank: int = 128
    action_mlp: int = 4096
    action_dim: int = 32
    horizon: int = 50
    max_text: int = 200
    max_views: int = 16
    query_chunk: int = 64

    @property
    def engram_columns(self):
        return self.engram_heads * (self.engram_max_ngram - 1)

    @property
    def image_tokens(self):
        grid = math.ceil((self.image_size // self.patch_size) / self.downsample)
        # start + each row's features and newline + end
        return grid * grid + grid + 2

    def validate(self):
        if len(self.compress_ratios) != self.layers or not 0 < self.encoder_layers < self.layers:
            raise ValueError("Invalid CED layer schedule")
        if self.encoder_layers not in self.kv_sources:
            raise ValueError("First decoder layer must project its global KV from final encoder states")
        if self.heads % self.o_groups or self.rope_dim % 2 or self.rope_dim > min(self.head_dim, self.index_dim):
            raise ValueError("Invalid low-rank attention dimensions")
        if self.vision_width % self.vision_heads or (self.vision_width // self.vision_heads) % 4:
            raise ValueError("2D-RoPE vision head dimension must be divisible by four")
        if self.action_layers != self.layers or self.action_width % 2 or self.topk > self.experts:
            raise ValueError("MoT requires one action expert per VLM layer and valid MoE dimensions")
        if self.image_size % self.patch_size or self.horizon != 50:
            raise ValueError("Patch-divisible images and 50-action horizon required")
        for i in range(self.layers):
            if i in self.kv_sources and i not in self.index_sources:
                raise ValueError("KV Full Mode requires an index-key owner")
            if i in self.index_sources and self.compress_ratios[i] == 0:
                raise ValueError("Index source must use global attention")


def get_config(name: str) -> Config:
    base = Config()
    tiny = replace(base, name="tiny", vocab_size=512, width=64, layers=8, encoder_layers=4,
                   heads=4, head_dim=16, rope_dim=4, q_rank=16, o_rank=16, o_groups=2,
                   experts=4, topk=2, expert_dim=32, window=16,
                   compress_ratios=(0, 2, 2, 2, 1, 1, 1, 0), kv_sources=(1, 4),
                   index_sources=(1, 2, 4, 5), index_heads=2, index_dim=8, index_topk=8,
                   candidate_source=4, candidate_blocks=2, candidate_block_size=4,
                   engram_layers=(1, 3), engram_buckets=127, engram_heads=2, engram_dim=8,
                   vision_width=32, vision_layers=2, vision_heads=4, vision_mlp=64,
                   image_size=84, action_width=32, action_layers=8, action_q_rank=8, action_o_rank=8, action_mlp=64)
    configs = {"tiny": tiny,
               "tiny_teacher": replace(tiny, name="tiny_teacher", width=96, heads=6,
                                       experts=8, expert_dim=64, q_rank=24,
                                       vision_width=48, vision_heads=6, action_width=48, action_q_rank=12),
               "student30b": replace(base, name="student30b", experts=24, expert_dim=1408,
                                     engram_buckets=32771),
               "student300b": base}
    if name not in configs:
        raise ValueError(f"Unknown config {name!r}")
    c = configs[name]
    if name == "student300b":
        # Calibrate a useful architectural dimension, not a dummy padding tensor.
        # Memory table rows are the final budget variable; round to 1024 buckets
        # per hash. Every allocated parameter participates in real n-gram lookup.
        with torch.device("meta"):
            probe = VLA(base)
        count = sum(p.numel() for p in probe.parameters())
        per_bucket = len(base.engram_layers) * base.engram_columns * base.engram_dim
        buckets = base.engram_buckets + round((300_000_000_000 - count) / (per_bucket * 1024)) * 1024
        c = replace(base, engram_buckets=buckets)
    c.validate()
    return c


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rotary(x: Tensor, pos: Tensor, dim: int, theta=10000., inverse=False):
    """Rotate the last dim channels; x [B,L,H,D], pos [L] or [B,L]."""
    freq = theta ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    angles = pos.float()[..., None] * freq
    if pos.ndim == 1:
        angles = angles[None, :, None]
    else:
        angles = angles[:, :, None]
    if inverse:
        angles = -angles
    a, b = x[..., -dim:].float().chunk(2, -1)
    tail = torch.cat((a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()), -1)
    return torch.cat((x[..., :-dim], tail.to(x.dtype)), -1)


class SwiGLU(nn.Module):
    def __init__(self, width, inner, limit=10.):
        super().__init__()
        self.gate, self.up = nn.Linear(width, inner, bias=False), nn.Linear(width, inner, bias=False)
        self.down, self.limit = nn.Linear(inner, width, bias=False), limit

    def forward(self, x):
        g, u = self.gate(x), self.up(x)
        if self.limit:
            g, u = g.clamp(max=self.limit), u.clamp(-self.limit, self.limit)
        return self.down(F.silu(g) * u)


class VisionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.vision_width
        self.heads, self.dim = c.vision_heads, d // c.vision_heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = SwiGLU(d, c.vision_mlp, limit=0)

    def forward(self, x, ypos, xpos):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, self.dim).permute(2, 0, 1, 3, 4)
        # Half the channels use vertical position; half horizontal position.
        def rotate_2d(t):
            a, z = t.chunk(2, -1)
            return torch.cat((rotary(a, ypos, self.dim // 2), rotary(z, xpos, self.dim // 2)), -1)
        q, k = rotate_2d(q), rotate_2d(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.out(y.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(self.n2(x))


class DeepSeekViT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.patch = nn.Conv2d(3, c.vision_width, c.patch_size, stride=c.patch_size)
        self.blocks = nn.ModuleList([VisionBlock(c) for _ in range(c.vision_layers)])
        self.norm = RMSNorm(c.vision_width)
        self.align1 = nn.Linear(c.vision_width * c.downsample**2, c.width)
        self.align2 = nn.Linear(c.width, c.width)
        self.start, self.end, self.newline = [nn.Parameter(torch.randn(c.width) * 0.02) for _ in range(3)]

    def forward(self, images):
        b, views, channels, height, width = images.shape
        x = self.patch(images.reshape(b * views, channels, height, width))
        gh, gw = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        ypos = torch.arange(gh, device=x.device).repeat_interleave(gw)
        xpos = torch.arange(gw, device=x.device).repeat(gh)
        for block in self.blocks:
            x = block(x, ypos, xpos)
        x = self.norm(x).transpose(1, 2).reshape(b * views, -1, gh, gw)
        r = self.c.downsample
        x = F.pad(x, (0, -gw % r, 0, -gh % r))
        out_h, out_w = x.shape[-2] // r, x.shape[-1] // r
        # Same channel-first 3x3 pixel unshuffle ordering as official unfold.
        x = F.unfold(x, r, stride=r).transpose(1, 2)
        x = self.align2(F.gelu(self.align1(x))).view(b * views, out_h, out_w, -1)
        nl = self.newline.to(x.dtype).view(1, 1, 1, -1).expand(b * views, out_h, 1, -1)
        x = torch.cat((x, nl), 2).flatten(1, 2)
        start = self.start.to(x.dtype).view(1, 1, -1).expand(b * views, 1, -1)
        end = self.end.to(x.dtype).view(1, 1, -1).expand(b * views, 1, -1)
        return torch.cat((start, x, end), 1).reshape(b, -1, self.c.width)


class MoE(nn.Module):
    """sqrt(softplus) top-k routing + one shared expert, correction biases."""
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.router = nn.Linear(c.width, c.experts, bias=False)
        # Non-gradient routing balance correction is separate for image/text.
        self.register_buffer("bias_text", torch.zeros(c.experts))
        self.register_buffer("bias_image", torch.zeros(c.experts))
        self.experts = nn.ModuleList([SwiGLU(c.width, c.expert_dim, c.swiglu_limit) for _ in range(c.experts)])
        self.shared = SwiGLU(c.width, c.expert_dim, c.swiglu_limit)

    def forward(self, x, image_mask, valid):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        raw = F.softplus(F.linear(flat.float(), self.router.weight.float())).sqrt()
        bias = torch.where(image_mask.flatten()[:, None], self.bias_image.float(), self.bias_text.float())
        ids = (raw + bias).topk(self.c.topk, -1).indices
        weights = raw.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20) * self.c.route_scale
        y = self.shared(flat)
        for i, expert in enumerate(self.experts):
            rows, ranks = torch.where((ids == i) & valid.flatten()[:, None])
            if rows.numel():
                contribution = expert(flat[rows]) * weights[rows, ranks, None].to(flat.dtype)
                y = y.index_add(0, rows, contribution)
        if self.training:
            # Auxiliary-loss-free load balancing: update only selection bias.
            with torch.no_grad():
                for is_image, buffer in ((True, self.bias_image), (False, self.bias_text)):
                    take = valid.flatten() & (image_mask.flatten() == is_image)
                    counts = torch.bincount(ids[take].flatten(), minlength=self.c.experts).float()
                    if take.any():
                        buffer.add_(0.001 * (counts.mean() - counts).sign().to(buffer.dtype))
        return y.view(shape) * valid[:, :, None]


class Engram(nn.Module):
    """Multihash 2/3/4-gram memory. Hashes exclude images and padding.

    The released tokenizer's compressed-ID map is deliberately not assumed.
    These deterministic hashes define a student memory requiring distillation.
    """
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.table = nn.Embedding(c.engram_columns * c.engram_buckets, c.engram_dim)
        self.project = nn.Linear(c.engram_columns * c.engram_dim, (c.hc_mult + 1) * c.width, bias=False)
        self.q_weight = nn.Parameter(torch.ones(c.hc_mult, c.width))
        self.k_weight = nn.Parameter(torch.ones(c.hc_mult, c.width))

    def forward(self, h, ids, text_valid):
        c = self.c
        columns, masks = [], []
        for n in range(2, c.engram_max_ngram + 1):
            code = torch.zeros_like(ids)
            eligible = text_valid.clone()
            for offset in range(n):
                shifted = F.pad(ids, (offset, 0))[:, :ids.shape[1]]
                mask = F.pad(text_valid, (offset, 0), value=False)[:, :ids.shape[1]]
                # Mod at every step avoids signed int64 overflow for long IDs.
                code = (code * 1000003 + shifted + 1).remainder(c.engram_buckets)
                eligible = eligible & mask
            for head in range(c.engram_heads):
                column = len(columns)
                hashed = (code * (2 * head + 1) + head * 104729).remainder(c.engram_buckets)
                columns.append(hashed + column * c.engram_buckets)
                masks.append(eligible)
        emb = self.table(torch.stack(columns, -1)) * torch.stack(masks, -1)[..., None]
        key, value = self.project(emb.flatten(-2)).split((c.hc_mult * c.width, c.width), -1)
        key = key.float().view(*ids.shape, c.hc_mult, c.width)
        hf = h.float()
        norm = torch.rsqrt(hf.square().mean(-1) + c.eps) * torch.rsqrt(key.square().mean(-1) + c.eps)
        dot = (hf * key * self.q_weight.float() * self.k_weight.float()).sum(-1) * norm / math.sqrt(c.width)
        gate = torch.sigmoid(torch.sign(dot) * dot.abs().clamp_min(1e-6).sqrt())
        gate = gate * text_valid[..., None]
        return (hf + gate[..., None] * value.float().unsqueeze(-2)).to(h.dtype)


class HyperMix(nn.Module):
    """Single-pass mHC: produces pre for NEXT sublayer, post/comb for current."""
    def __init__(self, c):
        super().__init__()
        self.c = c
        n = c.hc_mult
        self.fn = nn.Linear(n * c.width, (n + 2) * n, bias=False)
        self.base = nn.Parameter(torch.zeros((n + 2) * n))
        self.scale = nn.Parameter(torch.full((3,), 0.01))

    def forward(self, h):
        n, eps = self.c.hc_mult, self.c.eps
        flat = h.float().flatten(-2)
        z = F.linear(flat, self.fn.weight.float()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
        pre, post, matrix = z.split((n, n, n * n), -1)
        bpre, bpost, bmatrix = self.base.float().split((n, n, n * n), -1)
        pre = torch.sigmoid(pre * self.scale[0].float() + bpre) + eps
        post = 2 * torch.sigmoid(post * self.scale[1].float() + bpost)
        matrix = (matrix * self.scale[2].float() + bmatrix).view(*h.shape[:2], n, n).softmax(-1) + eps
        for _ in range(self.c.sinkhorn_iters):
            matrix = matrix / matrix.sum(-2, keepdim=True).clamp_min(eps)
            matrix = matrix / matrix.sum(-1, keepdim=True).clamp_min(eps)
        return pre, post, matrix

    @staticmethod
    def collapse(h, pre):
        return (h.float() * pre[..., None]).sum(-2).to(h.dtype)

    @staticmethod
    def expand(y, h, post, matrix):
        # comb[i,j] routes input stream i into output stream j.
        mixed = torch.einsum("blij,blid->bljd", matrix, h.float())
        return (mixed + post[..., None] * y.float().unsqueeze(-2)).to(h.dtype)


class Compressor(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.ratio = ratio
        self.kv = nn.Linear(c.width, c.head_dim, bias=False)
        self.gate = nn.Linear(c.width, c.head_dim, bias=False) if ratio > 1 else None
        self.norm = RMSNorm(c.head_dim, c.eps)

    def forward(self, x, valid):
        r, length = self.ratio, x.shape[1]
        count = length // r
        y = self.kv(x[:, :count * r]).view(x.shape[0], count, r, -1)
        vm = valid[:, :count * r].view(x.shape[0], count, r)
        if r > 1:
            score = self.gate(x[:, :count * r]).view_as(y).float()
            prob = score.masked_fill(~vm[..., None], -1e9).softmax(2) * vm[..., None]
            prob = prob / prob.sum(2, keepdim=True).clamp_min(1e-9)
            y = (y.float() * prob).sum(2).to(x.dtype)
        else:
            y = y.squeeze(2)
        return self.norm(y), vm.any(-1)


@dataclass
class AttentionRuntime:
    """Per-forward CSA2 state: never global and never shared across batches."""
    latent: Tensor | None = None
    latent_valid: Tensor | None = None
    rotated: Tensor | None = None
    index_key: Tensor | None = None
    indices: Tensor | None = None
    candidates: Tensor | None = None
    ratio: int = 0


class Indexer(nn.Module):
    def __init__(self, c, owns_k):
        super().__init__()
        self.c, self.owns_k = c, owns_k
        self.q = nn.Linear(c.q_rank, c.index_heads * c.index_dim, bias=False)
        self.weights = nn.Linear(c.width, c.index_heads, bias=False)
        self.key = nn.Linear(c.head_dim, c.index_dim, bias=False) if owns_k else None
        self.norm = RMSNorm(c.index_dim, c.eps) if owns_k else None

    def forward(self, x, qr, main_q, valid, runtime, layer):
        c, b, length = self.c, x.shape[0], x.shape[1]
        r, m = runtime.ratio, runtime.latent.shape[1]
        kpos = torch.arange(m, device=x.device) * r
        if self.owns_k:
            ik = self.norm(self.key(runtime.latent))
            runtime.index_key = rotary(ik[:, :, None], kpos, c.rope_dim, 160000.)[:, :, 0]
        iq = self.q(qr).view(b, length, c.index_heads, c.index_dim)
        iq = rotary(iq, torch.arange(length, device=x.device), c.rope_dim, 160000.)
        weights = self.weights(x).float() / math.sqrt(c.index_dim * c.index_heads)
        result, candidates, auxs = [], [], []
        for start in range(0, length, c.query_chunk):
            end = min(start + c.query_chunk, length)
            pos = torch.arange(start, end, device=x.device)
            scores = torch.einsum("bqhd,bmd->bqhm", iq[:, start:end].float(), runtime.index_key.float()).relu()
            scores = (scores * weights[:, start:end, :, None]).sum(2)
            allowed = ((torch.arange(m, device=x.device) + 1) * r <= pos[:, None] + 1)[None]
            allowed = allowed & runtime.latent_valid[:, None]
            if layer > c.candidate_source and runtime.candidates is not None:
                allowed = allowed & runtime.candidates[:, start:end]
            safe_scores = scores.masked_fill(~allowed, -1e9)
            if layer == c.candidate_source:
                blocks = F.pad(safe_scores, (0, -m % c.candidate_block_size), value=-1e9)
                block_score = blocks.unflatten(-1, (-1, c.candidate_block_size)).amax(-1)
                last = (pos // r) // c.candidate_block_size
                block_score = block_score.masked_fill(torch.arange(block_score.shape[-1], device=x.device)[None, None] == last[None, :, None], 1e9)
                block_ids = block_score.topk(min(c.candidate_blocks, block_score.shape[-1]), -1).indices
                keep = torch.zeros_like(block_score, dtype=torch.bool).scatter_(-1, block_ids, True)
                candidates.append(keep.repeat_interleave(c.candidate_block_size, -1)[..., :m] & allowed)
            top = safe_scores.topk(min(c.index_topk, m), -1)
            good = allowed.gather(-1, top.indices)
            result.append(torch.where(good, top.indices, -1))
            if self.training:
                # Hard Top-K has no derivative. Distill dense main-attention
                # probabilities into index scores, so indexer weights DO train.
                with torch.no_grad():
                    target_score = torch.einsum("bqhd,bmd->bqhm", main_q[:, start:end].float(), runtime.rotated.float())
                    target_score = target_score.mean(2) / math.sqrt(c.head_dim)
                    target = target_score.masked_fill(~allowed, -1e9).softmax(-1) * allowed
                    target = target / target.sum(-1, keepdim=True).clamp_min(1e-9)
                lp = safe_scores.log_softmax(-1)
                kl = (target * (target.clamp_min(1e-9).log() - lp)).sum(-1)
                active = allowed.any(-1) & valid[:, start:end]
                auxs.append((kl * active).sum() / active.sum().clamp_min(1))
        if candidates:
            runtime.candidates = torch.cat(candidates, 1)
        runtime.indices = torch.cat(result, 1)
        return torch.stack(auxs).mean() if auxs else x.new_zeros(())


class SparseAttention(nn.Module):
    """Float reference CSA2: local raw KV + shared compressed global KV.

    Full/Reindex/Reuse ownership matches the source schedule. Scores/gathers
    are chunked, but index retrieval is still O(S^2), not a production kernel.
    """
    def __init__(self, c, layer):
        super().__init__()
        self.c, self.layer, self.ratio = c, layer, c.compress_ratios[layer]
        self.qa, self.qnorm = nn.Linear(c.width, c.q_rank, bias=False), RMSNorm(c.q_rank, c.eps)
        self.qb = nn.Linear(c.q_rank, c.heads * c.head_dim, bias=False)
        self.kv, self.kvnorm = nn.Linear(c.width, c.head_dim, bias=False), RMSNorm(c.head_dim, c.eps)
        self.oa = nn.Parameter(torch.randn(c.o_groups, c.o_rank, c.heads * c.head_dim // c.o_groups) * (c.head_dim * c.heads // c.o_groups)**-0.5)
        self.ob = nn.Linear(c.o_groups * c.o_rank, c.width, bias=False)
        self.sink = nn.Parameter(torch.zeros(c.heads))
        self.compressor = Compressor(c, self.ratio) if layer in c.kv_sources else None
        self.indexer = Indexer(c, layer in c.kv_sources) if layer in c.index_sources else None

    def forward(self, x, valid, runtime, capture_kv=False):
        c, b, length = self.c, x.shape[0], x.shape[1]
        positions = torch.arange(length, device=x.device)
        theta = 160000. if self.ratio else 10000.
        qr = self.qnorm(self.qa(x))
        q = rotary(self.qb(qr).view(b, length, c.heads, c.head_dim), positions, c.rope_dim, theta)
        local = rotary(self.kvnorm(self.kv(x))[:, :, None], positions, c.rope_dim, theta)[:, :, 0]
        aux = x.new_zeros(())
        if self.ratio:
            if self.compressor is not None:
                runtime.latent, runtime.latent_valid = self.compressor(x, valid)
                runtime.ratio = self.ratio
                runtime.rotated = rotary(runtime.latent[:, :, None], torch.arange(runtime.latent.shape[1], device=x.device) * self.ratio, c.rope_dim, theta)[:, :, 0]
            if runtime.ratio != self.ratio:
                raise RuntimeError("Missing Full Mode KV source for this ratio")
            if self.indexer is not None:
                aux = self.indexer(x, qr, q, valid, runtime, self.layer)
            all_kv = torch.cat((local, runtime.rotated), 1)
        else:
            all_kv = local
        out = []
        for start in range(0, length, c.query_chunk):
            end = min(start + c.query_chunk, length)
            pos = positions[start:end]
            local_ids = pos[:, None] - torch.arange(c.window - 1, -1, -1, device=x.device)[None]
            local_ok = local_ids >= 0
            ids = local_ids.clamp_min(0)[None].expand(b, -1, -1)
            ok = local_ok[None] & valid[:, ids[0]]
            if self.ratio:
                global_ids = runtime.indices[:, start:end]
                ids = torch.cat((ids, global_ids.clamp_min(0) + length), -1)
                ok = torch.cat((ok, global_ids >= 0), -1)
            # Advanced indexing gathers only W+K values per query, not S*S*D.
            values = all_kv[torch.arange(b, device=x.device)[:, None, None], ids]
            score = torch.einsum("bqhd,bqkd->bqhk", q[:, start:end].float(), values.float()) / math.sqrt(c.head_dim)
            score = score.masked_fill(~ok[:, :, None], -torch.inf)
            sink = self.sink.float().view(1, 1, -1, 1).expand(b, end - start, -1, -1)
            probs = torch.cat((score, sink), -1).softmax(-1)[..., :-1]
            y = torch.einsum("bqhk,bqkd->bqhd", probs, values.float()).to(x.dtype)
            out.append(y)
        y = rotary(torch.cat(out, 1), positions, c.rope_dim, theta, inverse=True)
        grouped = y.reshape(b, length, c.o_groups, -1)
        y = torch.einsum("blgd,grd->blgr", grouped, self.oa.to(x.dtype))
        result = self.ob(y.flatten(2)) * valid[..., None]
        return (result, aux, local) if capture_kv else (result, aux)


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.attention, self.ffn = SparseAttention(c, layer), MoE(c)
        self.attn_mix, self.ffn_mix = HyperMix(c), HyperMix(c)
        self.n1, self.n2 = RMSNorm(c.width, c.eps), RMSNorm(c.width, c.eps)
        self.engram = Engram(c) if layer in c.engram_layers else None

    def forward(self, h, pre, valid, image_mask, ids, runtime, capture_kv=False):
        if self.engram is not None:
            h = self.engram(h, ids, valid & ~image_mask)
        attn_pre, post, comb = self.attn_mix(h)
        result = self.attention(self.n1(HyperMix.collapse(h, pre)), valid, runtime, capture_kv)
        y, aux = result[:2]
        h = HyperMix.expand(y, h, post, comb)
        ffn_pre, post, comb = self.ffn_mix(h)
        y = self.ffn(self.n2(HyperMix.collapse(h, attn_pre)), image_mask, valid)
        output = (HyperMix.expand(y, h, post, comb), ffn_pre, aux)
        return (*output, result[2]) if capture_kv else output


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.vision, self.embedding = DeepSeekViT(c), nn.Embedding(c.vocab_size, c.width)
        self.layers = nn.ModuleList([Block(c, i) for i in range(c.layers)])
        self.norm, self.lm_head = RMSNorm(c.width, c.eps), nn.Linear(c.width, c.vocab_size, bias=False)

    def embed_prefix(self, images, text, text_mask=None, view_mask=None):
        c, b, views = self.c, images.shape[0], images.shape[1]
        if images.ndim != 5 or tuple(images.shape[2:]) != (3, c.image_size, c.image_size):
            raise ValueError("images must be [B,V,3,image_size,image_size], normalized floats")
        if not 3 <= views <= c.max_views or text.ndim != 2 or text.shape[0] != b or not 100 <= text.shape[1] <= c.max_text:
            raise ValueError("Need 3..16 views, text [B,100..200]")
        text_mask = torch.ones_like(text, dtype=torch.bool) if text_mask is None else text_mask
        view_mask = torch.ones(b, views, device=images.device, dtype=torch.bool) if view_mask is None else view_mask
        if text_mask.shape != text.shape or view_mask.shape != (b, views) or text_mask.dtype != torch.bool or view_mask.dtype != torch.bool:
            raise ValueError("Invalid boolean masks")
        visual = self.vision(images)
        visual_valid = view_mask.repeat_interleave(c.image_tokens, 1)
        valid = torch.cat((visual_valid, text_mask), 1)
        image_mask = torch.cat((torch.ones_like(visual_valid), torch.zeros_like(text_mask)), 1)
        ids = torch.cat((torch.zeros_like(visual_valid, dtype=torch.long), text), 1)
        x = torch.cat((visual, self.embedding(text)), 1)
        h = x.unsqueeze(2).expand(-1, -1, c.hc_mult, -1)
        # Identity initial collapse selects the first residual stream.
        pre = h.new_zeros(*h.shape[:2], c.hc_mult)
        pre[..., 0] = 1
        return h, pre, valid, image_mask, ids, visual.shape[1]

    def finish(self, h, pre, valid, visual_tokens, auxs, encoder_hidden, compute_logits):
        hidden = self.norm(HyperMix.collapse(h, pre))
        logits = self.lm_head(hidden[:, visual_tokens:]).float() if compute_logits else None
        return {"hidden": hidden, "encoder_hidden": encoder_hidden, "valid": valid,
                "logits": logits, "text_hidden": hidden[:, visual_tokens:],
                "indexer_loss": torch.stack(auxs).sum() / len(self.c.index_sources)}

    def forward(self, images, text, *, text_mask=None, view_mask=None, compute_logits=False):
        c = self.c
        h, pre, valid, image_mask, ids, visual_tokens = self.embed_prefix(images, text, text_mask, view_mask)
        runtime, auxs = AttentionRuntime(), []
        encoder_hidden = None
        for i, layer in enumerate(self.layers):
            # The first decoder Full Mode projects final encoder representations.
            # No decoder layer constructs global KV from its own later hidden state.
            if i == c.encoder_layers:
                encoder_hidden = HyperMix.collapse(h, pre)
            h, pre, aux = layer(h, pre, valid, image_mask, ids, runtime)
            auxs.append(aux)
        return self.finish(h, pre, valid, visual_tokens, auxs, encoder_hidden, compute_logits)


def time_embedding(t, width):
    periods = 0.004 * 1000 ** torch.linspace(0, 1, width // 2, device=t.device)
    angle = t.float()[:, None] * (2 * math.pi) / periods
    return torch.cat((angle.sin(), angle.cos()), -1)


class ActionExpert(nn.Module):
    """One modality-specific Transformer expert with ONE joint attention.

    Shared latent K=V and inverse output RoPE follow the DeepSeek prefix
    geometry; action Q/output projections and dense FFN have their own weights.
    A learned sink is included in the same softmax as prefix and suffix keys.
    """
    def __init__(self, c, layer):
        super().__init__()
        self.c = c
        self.theta = 160000. if c.compress_ratios[layer] else 10000.
        d = c.action_width
        self.n1, self.n2 = RMSNorm(d, c.eps), RMSNorm(d, c.eps)
        self.qa, self.qnorm = nn.Linear(d, c.action_q_rank, bias=False), RMSNorm(c.action_q_rank, c.eps)
        self.qb = nn.Linear(c.action_q_rank, c.heads * c.head_dim, bias=False)
        self.kv, self.kvnorm = nn.Linear(d, c.head_dim, bias=False), RMSNorm(c.head_dim, c.eps)
        group_dim = c.heads * c.head_dim // c.o_groups
        self.oa = nn.Parameter(torch.randn(c.o_groups, c.action_o_rank, group_dim) * group_dim**-0.5)
        self.ob = nn.Linear(c.o_groups * c.action_o_rank, d, bias=False)
        self.sink = nn.Parameter(torch.zeros(c.heads))
        self.ffn = SwiGLU(d, c.action_mlp, limit=0)
        self.modulation = nn.Linear(d, 6 * d)

    def project(self, x, cond, prefix_length):
        c, b, n = self.c, x.shape[0], x.shape[1]
        shift, scale, gate, fshift, fscale, fgate = self.modulation(F.silu(cond)).chunk(6, -1)
        y = self.n1(x) * (1 + scale[:, None]) + shift[:, None]
        pos = prefix_length + torch.arange(n, device=x.device)
        qr = self.qnorm(self.qa(y))
        q = rotary(self.qb(qr).view(b, n, c.heads, c.head_dim), pos, c.rope_dim, self.theta)
        kv = rotary(self.kvnorm(self.kv(y))[:, :, None], pos, c.rope_dim, self.theta)[:, :, 0]
        return q, kv, (gate, fshift, fscale, fgate), pos

    def finish(self, x, y, modulation, pos):
        c, b, n = self.c, x.shape[0], x.shape[1]
        gate, shift, scale, fgate = modulation
        y = rotary(y, pos, c.rope_dim, self.theta, inverse=True).reshape(b, n, c.o_groups, -1)
        y = torch.einsum("blgd,grd->blgr", y, self.oa.to(x.dtype))
        x = x + gate.tanh()[:, None] * self.ob(y.flatten(2))
        return x + fgate.tanh()[:, None] * self.ffn(self.n2(x) * (1 + scale[:, None]) + shift[:, None])

    def forward(self, x, cond, prefix_kv, prefix_valid):
        q, akv, modulation, pos = self.project(x, cond, prefix_kv.shape[1])
        kv = torch.cat((prefix_kv, akv), 1)
        # Prefix -> prefix only; state -> prefix/state; actions -> all.
        # This is the action-query block of a modality-routed joint attention.
        n = x.shape[1]
        suffix = torch.ones(n, n, device=x.device, dtype=torch.bool)
        suffix[0, 1:] = False
        allowed = torch.cat((prefix_valid[:, None].expand(-1, n, -1),
                             suffix[None].expand(x.shape[0], -1, -1)), -1)
        scores = torch.einsum("bqhd,bkd->bqhk", q.float(), kv.float()) / math.sqrt(self.c.head_dim)
        scores = scores.masked_fill(~allowed[:, :, None], -torch.inf)
        sink = self.sink.float()[None, None, :, None].expand(x.shape[0], n, -1, -1)
        probs = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
        y = torch.einsum("bqhk,bkd->bqhd", probs, kv.float()).to(x.dtype)
        return self.finish(x, y, modulation, pos)


@dataclass
class PrefixCache:
    # Native per-layer latent K=V, NOT projections of the final VLM hidden.
    kv: list[Tensor]
    valid: Tensor


class ActionMoT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.state_in, self.action_in = nn.Linear(c.action_dim, c.action_width), nn.Linear(c.action_dim, c.action_width)
        self.time = nn.Sequential(nn.Linear(c.action_width, c.action_width), nn.SiLU(), nn.Linear(c.action_width, c.action_width))
        self.position = nn.Parameter(torch.randn(1, c.horizon, c.action_width) * 0.02)
        self.blocks = nn.ModuleList([ActionExpert(c, i) for i in range(c.action_layers)])
        self.norm, self.out = RMSNorm(c.action_width, c.eps), nn.Linear(c.action_width, c.action_dim)

    def embed(self, state, actions, t):
        c = self.c
        if actions.shape != (state.shape[0], c.horizon, c.action_dim) or t.shape != (state.shape[0],):
            raise ValueError("Expected actions [B,50,action_dim], timestep [B]")
        x = torch.cat((self.state_in(state)[:, None], self.action_in(actions) + self.position.to(actions.dtype)), 1)
        cond = self.time(time_embedding(t, c.action_width).to(state.dtype))
        return x, cond

    def decode(self, x):
        return self.out(self.norm(x[:, -self.c.horizon:]))

    def forward(self, state, actions, t, cache):
        x, cond = self.embed(state, actions, t)
        for expert, kv in zip(self.blocks, cache.kv):
            x = expert(x, cond, kv, cache.valid)
        return self.decode(x)


class VLA(nn.Module):
    """Layer-paired MoT; prefix cannot attend to the state/action stream."""
    def __init__(self, c):
        super().__init__()
        c.validate()
        self.config = c
        self.backbone, self.action = Backbone(c), ActionMoT(c)

    def prefill(self, images, text, *, text_mask=None, view_mask=None, compute_logits=False):
        c = self.config
        h, pre, valid, image_mask, ids, visual_tokens = self.backbone.embed_prefix(images, text, text_mask, view_mask)
        runtime, auxs, keys = AttentionRuntime(), [], []
        encoder_hidden = None
        for i, layer in enumerate(self.backbone.layers):
            if i == c.encoder_layers:
                encoder_hidden = HyperMix.collapse(h, pre)
            h, pre, aux, kv = layer(h, pre, valid, image_mask, ids, runtime, capture_kv=True)
            auxs.append(aux)
            keys.append(kv)
        features = self.backbone.finish(h, pre, valid, visual_tokens, auxs, encoder_hidden, compute_logits)
        return PrefixCache(keys, valid), features

    def forward(self, images, text, state, noisy_actions, t, *, text_mask=None, view_mask=None, compute_logits=False):
        # Uncached joint path: each corresponding prefix/action layer executes
        # before either stream moves to the next layer. Used for training and
        # as an independent reference for the cached sampling path.
        if state.shape != (images.shape[0], self.config.action_dim):
            raise ValueError("state must be [B,action_dim]")
        c = self.config
        h, pre, valid, image_mask, ids, visual_tokens = self.backbone.embed_prefix(images, text, text_mask, view_mask)
        a, cond = self.action.embed(state, noisy_actions, t)
        runtime, auxs, encoder_hidden = AttentionRuntime(), [], None
        for i, (layer, expert) in enumerate(zip(self.backbone.layers, self.action.blocks)):
            if i == c.encoder_layers:
                encoder_hidden = HyperMix.collapse(h, pre)
            h, pre, aux, kv = layer(h, pre, valid, image_mask, ids, runtime, capture_kv=True)
            a = expert(a, cond, kv, valid)
            auxs.append(aux)
        features = self.backbone.finish(h, pre, valid, visual_tokens, auxs, encoder_hidden, compute_logits)
        return self.action.decode(a), features

    @torch.inference_mode()
    def sample_actions(self, images, text, state, *, num_steps=10, noise=None, generator=None,
                       text_mask=None, view_mask=None, use_cache=True):
        if self.training:
            raise RuntimeError("Call model.eval() before sampling")
        if num_steps < 1 or state.shape != (images.shape[0], self.config.action_dim):
            raise ValueError("Positive num_steps and state [B,action_dim] required")
        c = self.config
        cache = self.prefill(images, text, text_mask=text_mask, view_mask=view_mask)[0] if use_cache else None
        x = torch.randn(state.shape[0], c.horizon, c.action_dim, device=state.device, dtype=state.dtype, generator=generator) if noise is None else noise.clone()
        if x.shape != (state.shape[0], c.horizon, c.action_dim):
            raise ValueError("Invalid initial noise shape")
        for step in range(num_steps):
            # Keep the integration schedule in FP32 even for BF16 weights.
            t = torch.full((state.shape[0],), 1 - step / num_steps, device=x.device)
            velocity = self.action(state, x, t, cache) if use_cache else self(images, text, state, x, t, text_mask=text_mask, view_mask=view_mask)[0]
            x = x - velocity / num_steps
        return x


def checked_sample_actions(model, *inputs, **kwargs):
    """Measure native prefix reuse and real ten-step velocity evaluations."""
    if kwargs.get("num_steps", 10) != 10 or not kwargs.get("use_cache", True):
        raise AssertionError("Conformance sampling uses ten cached Euler steps")
    counts = {"prefix_prefills": 0, "native_prefix_kv": 0, "velocity_predictions": 0,
              "action_expert_evaluations": 0}
    times = []
    def prefix_hook(*args):
        counts["prefix_prefills"] += 1
    def native_hook(*args):
        counts["native_prefix_kv"] += 1
    def velocity_hook(module, args, result):
        counts["velocity_predictions"] += 1
        times.append(args[2].detach().clone())
    def expert_hook(*args):
        counts["action_expert_evaluations"] += 1
    handles = [model.backbone.vision.register_forward_hook(prefix_hook), model.action.register_forward_hook(velocity_hook)]
    handles += [layer.attention.kv.register_forward_hook(native_hook) for layer in model.backbone.layers]
    handles += [layer.register_forward_hook(expert_hook) for layer in model.action.blocks]
    try:
        actions = model.sample_actions(*inputs, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    assert counts == {"prefix_prefills": 1, "native_prefix_kv": model.config.layers,
                      "velocity_predictions": 10, "action_expert_evaluations": 10 * model.config.action_layers}, counts
    for i, t in enumerate(times):
        torch.testing.assert_close(t.float(), torch.full_like(t.float(), 1 - i / 10), atol=1e-6, rtol=0)
    return actions, counts


class Distiller(nn.Module):
    """Trainable hidden-width adapter, used only during distillation."""
    def __init__(self, student_width, teacher_width):
        super().__init__()
        self.project = nn.Identity() if student_width == teacher_width else nn.Linear(student_width, teacher_width, bias=False)

    def forward(self, student, teacher, mask, temperature=2.):
        s, t = student["logits"].float(), teacher["logits"].detach().float()
        kl = F.kl_div((s / temperature).log_softmax(-1), (t / temperature).softmax(-1), reduction="none").sum(-1)
        kd = (kl * mask).sum() / mask.sum().clamp_min(1) * temperature**2
        sh = F.normalize(self.project(student["text_hidden"]).float(), dim=-1)
        th = F.normalize(teacher["text_hidden"].detach().float(), dim=-1)
        hidden = ((sh - th).square().sum(-1) * mask).sum() / mask.sum().clamp_min(1)
        return kd, hidden


def dummy_inputs(c, batch, views, text_length, device, dtype=torch.float32):
    return (torch.rand(batch, views, 3, c.image_size, c.image_size, device=device, dtype=dtype) * 2 - 1,
            torch.randint(0, c.vocab_size, (batch, text_length), device=device),
            torch.randn(batch, c.action_dim, device=device, dtype=dtype))


def save_checkpoint(path, model, optimizer=None, step=0, distiller=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": CHECKPOINT_VERSION, "implementation_version": __version__, "architecture": ARCHITECTURE,
               "config": asdict(model.config), "state_dict": model.state_dict(),
               "implementation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "upstream_revision": SOURCE_REVISION,
               "step": step, "optimizer": optimizer.state_dict() if optimizer else None,
               "distiller": distiller.state_dict() if distiller is not None else None,
               "extra": extra, "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save(payload, path)


def load_checkpoint(path, device="cpu", dtype=torch.float32):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["version"] != CHECKPOINT_VERSION or data.get("architecture") != ARCHITECTURE:
        raise ValueError("Checkpoint schema version mismatch")
    raw = data["config"]
    for key in ("compress_ratios", "kv_sources", "index_sources", "engram_layers"):
        raw[key] = tuple(raw[key])
    # Instantiate on meta, then assign CPU tensors, avoiding a second full copy.
    with torch.device("meta"):
        model = VLA(Config(**raw))
    model.load_state_dict(data["state_dict"], assign=True, strict=True)
    return model.to(device=device, dtype=dtype), data


def train_dummy(c, *, device="cpu", steps=5, batch=2, views=3, text_length=100,
                checkpoint=None, teacher_checkpoint=None, lr=3e-4):
    if steps < 1:
        raise ValueError("Training steps must be positive")
    torch.manual_seed(20261024)
    student = VLA(c).to(device).train()
    if teacher_checkpoint:
        teacher, _ = load_checkpoint(teacher_checkpoint, device)
    else:
        if c.name != "tiny":
            raise ValueError("Non-tiny distillation requires --teacher-checkpoint in this reference format")
        teacher = VLA(replace(get_config("tiny_teacher"), image_size=c.image_size)).to(device)
    teacher.eval().requires_grad_(False)
    if teacher.config.vocab_size != c.vocab_size or teacher.config.image_size != c.image_size:
        raise ValueError("Teacher/student vocabulary and image preprocessing must match")
    distiller = Distiller(c.width, teacher.config.width).to(device)
    optimizer = torch.optim.AdamW(list(student.parameters()) + list(distiller.parameters()), lr=lr, weight_decay=0.01)
    images, text, state = dummy_inputs(c, batch, views, text_length, device)
    mask = torch.ones_like(text, dtype=torch.bool)
    mask[0, -7:] = False
    target = torch.randn(batch, c.horizon, c.action_dim, device=device)
    # A fixed dummy batch/noise/timestep makes loss evolution interpretable.
    noise = torch.randn_like(target)
    t = torch.distributions.Beta(1.5, 1.).sample((batch,)).to(device) * 0.999 + 0.001
    noisy = t[:, None, None] * noise + (1 - t[:, None, None]) * target
    with torch.no_grad():
        tf = teacher.backbone(images, text, text_mask=mask, compute_logits=True)
    history = []
    vision_before = student.backbone.vision.patch.weight.detach().clone()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        velocity, sf = student(images, text, state, noisy, t, text_mask=mask, compute_logits=True)
        flow = F.mse_loss(velocity.float(), (noise - target).float())
        kd, hidden = distiller(sf, tf, mask)
        logits, labels = sf["logits"][:, :-1], text[:, 1:]
        ce_per = F.cross_entropy(logits.reshape(-1, c.vocab_size), labels.reshape(-1), reduction="none").view_as(labels)
        ce_mask = mask[:, 1:] & mask[:, :-1]
        ce = (ce_per * ce_mask).sum() / ce_mask.sum().clamp_min(1)
        # VLM is distilled from teacher logits + hidden states; action expert is trained
        # on action flow targets (the original teacher has no robot action head).
        loss = flow + 0.5 * kd + 0.1 * hidden + 0.1 * ce + 0.01 * sf["indexer_loss"]
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite training loss")
        if step == 0:
            probes = {"vision": student.backbone.vision.patch.weight,
                      "vlm_embedding": student.backbone.embedding.weight,
                      "action_head": student.action.out.weight}
            probes.update({f"native_prefix_kv_{i}": layer.attention.kv.weight
                           for i, layer in enumerate(student.backbone.layers)})
            flow_grads = torch.autograd.grad(flow, list(probes.values()), retain_graph=True, allow_unused=True)
            flow_gradients = {name: g.abs().sum().item() if g is not None else None
                              for name, g in zip(probes, flow_grads)}
            assert all(g is not None and math.isfinite(g) and g > 0 for g in flow_gradients.values()), flow_gradients
            kd_grads = torch.autograd.grad(kd, list(probes.values())[:3], retain_graph=True, allow_unused=True)
            kd_gradients = {name: g.abs().sum().item() if g is not None else None
                            for name, g in zip(list(probes)[:3], kd_grads)}
            assert kd_gradients["vision"] > 0 and kd_gradients["vlm_embedding"] > 0
            assert kd_gradients["action_head"] is None
        loss.backward()
        for name, p in student.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise AssertionError(f"Nonfinite gradient: {name}")
        grad_norm = torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(distiller.parameters()), 1.)
        if step == 0:
            gradient_checks = {"vision": student.backbone.vision.patch.weight.grad.abs().sum().item(),
                               "router": student.backbone.layers[0].ffn.router.weight.grad.abs().sum().item(),
                               "engram": student.backbone.layers[c.engram_layers[0]].engram.table.weight.grad.abs().sum().item(),
                               "indexer": student.backbone.layers[c.index_sources[0]].attention.indexer.q.weight.grad.abs().sum().item(),
                               "action": student.action.out.weight.grad.abs().sum().item(),
                               "lm_head": student.backbone.lm_head.weight.grad.abs().sum().item()}
            assert all(value > 0 for value in gradient_checks.values()), gradient_checks
            assert all(p.grad is None for p in teacher.parameters())
        optimizer.step()
        row = {"step": step + 1, "total": loss.item(), "flow": flow.item(), "kd_kl": kd.item(),
               "hidden": hidden.item(), "ce": ce.item(), "indexer": sf["indexer_loss"].item(),
               "grad_norm_before_clip": grad_norm.item()}
        history.append(row)
    assert not torch.equal(vision_before, student.backbone.vision.patch.weight)
    if checkpoint:
        save_checkpoint(checkpoint, student, optimizer, steps, distiller,
                        {"teacher": str(teacher_checkpoint) if teacher_checkpoint else "random tiny_teacher; pipeline test only",
                         "teacher_config": asdict(teacher.config), "history": history})
    return student.eval(), {"history": history, "gradient_checks": gradient_checks,
                            "flow_gradient_abs_sums": flow_gradients,
                            "kd_gradient_abs_sums": kd_gradients,
                            "same_optimizer_and_backward": True,
                            "student_config": asdict(c), "teacher_config": asdict(teacher.config),
                            "batch_size": batch, "views": views, "text_tokens": text_length,
                            "prefix_tokens": views * c.image_tokens + text_length,
                            "image_size": c.image_size, "steps": steps, "learning_rate": lr,
                            "architecture": ARCHITECTURE, "joint_training": True, "teacher_frozen": True, "vision_updated": True,
                            "teacher_kind": "checkpoint" if teacher_checkpoint else "random dummy teacher"}


def parameter_report(c):
    with torch.device("meta"):
        model = VLA(c)
    count = sum(p.numel() for p in model.parameters())
    groups = {"vision": sum(p.numel() for p in model.backbone.vision.parameters()),
              "embedding_lm_head": sum(p.numel() for m in (model.backbone.embedding, model.backbone.lm_head) for p in m.parameters()),
              "engram": sum(p.numel() for l in model.backbone.layers if l.engram is not None for p in l.engram.parameters()),
              "action_mot": sum(p.numel() for p in model.action.parameters())}
    groups["transformer_other"] = count - sum(groups.values())
    # Unique parameter sets touched per token, excluding lookup table storage;
    # vision preprocessing and auxiliary LM output projection are separate costs.
    expert_active = c.layers * 3 * c.width * c.expert_dim * (c.topk + 1)
    all_expert = c.layers * 3 * c.width * c.expert_dim * (c.experts + 1)
    return {"config": asdict(c), "parameters": count, "billions": count / 1e9,
            "architecture": ARCHITECTURE, "layer_pairs": c.layers, "extra_prefix_kv_projection_parameters": 0,
            "groups": groups, "weights_bf16_gib": count * 2 / 2**30,
            "active_expert_parameters_all_layers_per_token": expert_active,
            "stored_expert_parameters": all_expert,
            "prefix_tokens_range": [3 * c.image_tokens + 100, 16 * c.image_tokens + 200],
            "validation": "meta shapes only for large models; no trained 300B weights"}


def environment():
    return {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "architecture": ARCHITECTURE, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "implementation_version": __version__, "upstream_revision": SOURCE_REVISION}


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, data):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def run_mot_checks(model, device):
    """Architectural checks beyond output shape: joint softmax, layer use,
    prefix isolation and ten-step cached/uncached equivalence.
    """
    c = model.config
    assert len(model.action.blocks) == len(model.backbone.layers) == c.layers
    assert not any("cross_" in name or name.startswith("memory") for name, _ in model.action.named_parameters())
    with torch.inference_mode():
        images, text, state = dummy_inputs(c, 2, 3, 100, device)
        noise = torch.randn(2, 50, c.action_dim, device=device)
        t = torch.tensor([0.3, 0.7], device=device)
        tm, vm = torch.ones_like(text, dtype=torch.bool), torch.ones(2, 3, device=device, dtype=torch.bool)
        tm[0, -9:], vm[0, 1] = False, False
        cache, features = model.prefill(images, text, text_mask=tm, view_mask=vm, compute_logits=True)
        assert len(cache.kv) == c.layers
        shape = (2, 3 * c.image_tokens + 100, c.head_dim)
        assert all(tuple(k.shape) == shape for k in cache.kv)
        cached = model.action(state, noise, t, cache)
        joint, joint_features = model(images, text, state, noise, t, text_mask=tm, view_mask=vm, compute_logits=True)
        torch.testing.assert_close(cached, joint, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(features["hidden"], joint_features["hidden"], atol=1e-5, rtol=1e-5)
        _, changed_features = model(images, text, state + 8, noise * -3, 1 - t, text_mask=tm, view_mask=vm)
        torch.testing.assert_close(joint_features["hidden"], changed_features["hidden"], atol=0, rtol=0)
        cached_actions = model.sample_actions(images, text, state, noise=noise, text_mask=tm, view_mask=vm)
        joint_actions = model.sample_actions(images, text, state, noise=noise, text_mask=tm, view_mask=vm, use_cache=False)
        torch.testing.assert_close(cached_actions, joint_actions, atol=2e-5, rtol=2e-5)
        # Perturb only one cached layer, preserving every later cache. A final
        # hidden-only design would have no dependency on these earlier layers.
        layer_effects = []
        for i in range(c.layers):
            keys = list(cache.kv)
            keys[i] = keys[i] + 0.2 * torch.randn_like(keys[i])
            altered = model.action(state, noise, t, PrefixCache(keys, cache.valid))
            effect = (altered - cached).abs().max().item()
            assert effect > 1e-7, (i, effect)
            layer_effects.append(effect)
        # Independent oracle: construct one full prefix+suffix attention
        # matrix, including the learned sinks as explicit extra zero KV.
        # Its query blocks must agree with native sparse prefix attention
        # (shorter than window) and the action expert's joint attention.
        prefix, expert = model.backbone.layers[0].attention, model.action.blocks[0]
        pn, an, b = 7, 5, 2
        p = torch.randn(b, pn, c.width, device=device)
        a = torch.randn(b, an, c.action_width, device=device)
        cond = torch.randn(b, c.action_width, device=device)
        valid = torch.ones(b, pn, device=device, dtype=torch.bool)
        valid[0, -2:] = False
        positions = torch.arange(pn, device=device)
        pq = rotary(prefix.qb(prefix.qnorm(prefix.qa(p))).view(b, pn, c.heads, c.head_dim), positions, c.rope_dim)
        pkv = rotary(prefix.kvnorm(prefix.kv(p))[:, :, None], positions, c.rope_dim)[:, :, 0]
        aq, akv, modulation, apos = expert.project(a, cond, pn)
        q = torch.cat((pq, aq), 1).transpose(1, 2)
        kv = torch.cat((pkv, akv, torch.zeros(b, 1, c.head_dim, device=device)), 1)[:, None]
        allowed = torch.zeros(b, pn + an, pn + an + 1, device=device, dtype=torch.bool)
        allowed[:, :pn, :pn] = (positions[None] <= positions[:, None])[None] & valid[:, None]
        allowed[:, pn:, :pn] = valid[:, None]
        allowed[:, pn:, pn:pn+an] = True
        allowed[:, pn, pn+1:pn+an] = False
        allowed[:, :, -1] = True
        bias = torch.zeros(b, c.heads, pn + an, pn + an + 1, device=device).masked_fill(~allowed[:, None], -torch.inf)
        bias[:, :, :pn, -1] = prefix.sink[None, :, None]
        bias[:, :, pn:, -1] = expert.sink[None, :, None]
        y = F.scaled_dot_product_attention(q, kv, kv, attn_mask=bias).transpose(1, 2)
        expected = expert.finish(a, y[:, pn:], modulation, apos)
        actual = expert(a, cond, pkv, valid)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        py = rotary(y[:, :pn], positions, c.rope_dim, inverse=True).reshape(b, pn, c.o_groups, -1)
        py = prefix.ob(torch.einsum("blgd,grd->blgr", py, prefix.oa).flatten(2)) * valid[..., None]
        native, _ = prefix(p, valid, AttentionRuntime())
        torch.testing.assert_close(native, py, atol=2e-6, rtol=1e-5)
    return {"status": "passed", "layer_pairs": c.layers, "native_cache_shape_per_layer": list(shape),
            "single_joint_softmax_oracle_max_abs": (actual - expected).abs().max().item(),
            "joint_matrix_prefix_oracle_max_abs": (native - py).abs().max().item(),
            "cached_joint_velocity_max_abs": (cached - joint).abs().max().item(),
            "cached_joint_ten_step_max_abs": (cached_actions - joint_actions).abs().max().item(),
            "prefix_independent_of_state_actions_time": True,
            "per_layer_cache_intervention_max_abs": layer_effects,
            "no_final_hidden_memory_or_cross_attention": True, "euler_steps": 10}


def run_tests(device, artifacts):
    torch.set_num_threads(4)
    c = get_config("tiny")
    artifacts = Path(artifacts)
    checkpoint = artifacts / "test_student.pt"
    # Exercise the external teacher-checkpoint path too, with a reproducible
    # random teacher rather than implying that any real teacher was available.
    torch.manual_seed(20261024)
    teacher_path = artifacts / "dummy_teacher.pt"
    teacher = VLA(get_config("tiny_teacher"))
    save_checkpoint(teacher_path, teacher)
    del teacher
    model, training = train_dummy(c, device=device, steps=5, checkpoint=checkpoint, teacher_checkpoint=teacher_path)
    training["teacher_kind"] = "saved random dummy teacher; no pretrained weights"
    assert training["history"][-1]["total"] < training["history"][0]["total"]
    cases = [(b, v, t) for v in range(3, 17) for t in (100, 200) for b in (1, 2)] + [(2, 8, 150)]
    records = []
    with torch.inference_mode():
        for batch, views, length in cases:
            images, text, state = dummy_inputs(c, batch, views, length, device)
            sync(device)
            start = time.perf_counter()
            out, step_counts = checked_sample_actions(model, images, text, state)
            sync(device)
            assert out.shape == (batch, 50, 32) and torch.isfinite(out).all()
            records.append({"batch": batch, "views": views, "text_tokens": length,
                            "image_size": c.image_size, "prefix_tokens": views * c.image_tokens + length,
                            "output_shape": list(out.shape), "euler_steps": step_counts["velocity_predictions"],
                            "observed_calls": step_counts, "seconds": time.perf_counter() - start})
        images, text, state = dummy_inputs(c, 2, 3, 100, device)
        noise = torch.randn(2, 50, c.action_dim, device=device)
        text_mask, view_mask = torch.ones_like(text, dtype=torch.bool), torch.ones(2, 3, device=device, dtype=torch.bool)
        text_mask[0, -11:], view_mask[0, 1] = False, False
        out = model.sample_actions(images, text, state, noise=noise, num_steps=10, text_mask=text_mask, view_mask=view_mask)
        single = torch.cat([model.sample_actions(images[i:i+1], text[i:i+1], state[i:i+1], noise=noise[i:i+1], num_steps=10,
                            text_mask=text_mask[i:i+1], view_mask=view_mask[i:i+1]) for i in range(2)])
        torch.testing.assert_close(out, single, atol=1e-4, rtol=1e-4)
        changed_images, changed_text = images.clone(), text.clone()
        changed_images[0, 1] = 99
        changed_text[0, -11:] = (changed_text[0, -11:] + 19) % c.vocab_size
        changed = model.sample_actions(changed_images, changed_text, state, noise=noise, num_steps=10, text_mask=text_mask, view_mask=view_mask)
        torch.testing.assert_close(out, changed, atol=1e-4, rtol=1e-4)
        restored, data = load_checkpoint(checkpoint, device)
        restored.eval()
        restored_out = restored.sample_actions(images, text, state, noise=noise, num_steps=10, text_mask=text_mask, view_mask=view_mask)
        torch.testing.assert_close(out, restored_out, atol=2e-6, rtol=1e-5)
        # CUDA reductions can vary by a few ULPs after allocation/layout changes;
        # checkpoint storage itself must preserve every parameter/buffer exactly.
        restored_state = restored.state_dict()
        assert all(torch.equal(value, restored_state[name]) for name, value in model.state_dict().items())
        assert data["step"] == 5 and data["optimizer"] is not None and data["distiller"] is not None
        # Causal leakage: later text cannot change any earlier VLM hidden state,
        # including through compressed groups, top-k candidates, or Engram.
        a = model.backbone(images, text, text_mask=text_mask, view_mask=view_mask)
        later = text.clone()
        later[:, -20:] = (later[:, -20:] + 5) % c.vocab_size
        z = model.backbone(images, later, text_mask=text_mask, view_mask=view_mask)
        cutoff = images.shape[1] * c.image_tokens + 80
        torch.testing.assert_close(a["hidden"][:, :cutoff], z["hidden"][:, :cutoff], atol=1e-5, rtol=1e-5)
        # Prove each native VLM KV is computed once and reused ten times.
        ten_steps, counts = checked_sample_actions(model, images, text, state, noise=noise)
        assert torch.isfinite(ten_steps).all()
        mix = model.backbone.layers[0].attn_mix
        _, _, matrix = mix(torch.randn(2, 5, c.hc_mult, c.width, device=device))
        torch.testing.assert_close(matrix.sum(-1), torch.ones_like(matrix.sum(-1)), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(matrix.sum(-2), torch.ones_like(matrix.sum(-2)), atol=1e-5, rtol=1e-5)
        # Independently compute dense causal attention for a short window-only
        # layer, including its learned sink and inverse RoPE output transform.
        attn = model.backbone.layers[0].attention
        short = torch.randn(2, 7, c.width, device=device)
        short_valid = torch.ones(2, 7, dtype=torch.bool, device=device)
        short_valid[0, -2:] = False
        sparse, _ = attn(short, short_valid, AttentionRuntime())
        pos = torch.arange(7, device=device)
        qr = attn.qnorm(attn.qa(short))
        q = rotary(attn.qb(qr).view(2, 7, c.heads, c.head_dim), pos, c.rope_dim)
        kv = rotary(attn.kvnorm(attn.kv(short))[:, :, None], pos, c.rope_dim)[:, :, 0]
        scores = torch.einsum("bqhd,bkd->bqhk", q.float(), kv.float()) / math.sqrt(c.head_dim)
        allowed = (pos[None, :] <= pos[:, None])[None] & short_valid[:, None]
        scores = scores.masked_fill(~allowed[:, :, None], -torch.inf)
        sinks = attn.sink.view(1, 1, -1, 1).expand(2, 7, -1, -1)
        probs = torch.cat((scores, sinks), -1).softmax(-1)[..., :-1]
        y = torch.einsum("bqhk,bkd->bqhd", probs, kv)
        y = rotary(y, pos, c.rope_dim, inverse=True).reshape(2, 7, c.o_groups, -1)
        y = torch.einsum("blgd,grd->blgr", y, attn.oa)
        dense = attn.ob(y.flatten(2)) * short_valid[..., None]
        torch.testing.assert_close(sparse, dense, atol=2e-6, rtol=1e-5)
    mot_checks = run_mot_checks(model, device)
    # Production resolution AND production sequence lengths, still tiny widths.
    # At 546x546: 1521 ViT patches -> 169 features +13 newlines+2 delimiters/view.
    full_c = replace(c, image_size=546, query_chunk=32)
    full_model = VLA(full_c).to(device).eval()
    stress = []
    for batch, views, length in ((1, 3, 100), (2, 3, 200), (1, 16, 100), (2, 16, 200)):
        inputs = dummy_inputs(full_c, batch, views, length, device)
        sync(device)
        start = time.perf_counter()
        out_stress, step_counts = checked_sample_actions(full_model, *inputs)
        sync(device)
        assert out_stress.shape == (batch, 50, 32) and torch.isfinite(out_stress).all()
        stress.append({"batch": batch, "views": views, "text_tokens": length, "image_size": 546,
                       "prefix_tokens": views * full_c.image_tokens + length,
                       "output_shape": list(out_stress.shape), "euler_steps": step_counts["velocity_predictions"],
                       "observed_calls": step_counts, "seconds": time.perf_counter() - start})
    return {"status": "passed", "environment": environment(), "device": str(device),
            "tested_config": asdict(c), "training": training, "matrix_cases": len(records),
            "cases": records, "full_resolution_cases": stress,
            "mot_checks": mot_checks,
            "checks": {"batch_single_max_abs": (out - single).abs().max().item(),
                       "padding_invariance": True, "checkpoint_state_exact": True,
                       "checkpoint_output_max_abs": (out - restored_out).abs().max().item(),
                       "causal_no_future_leakage": True, "single_pass_mhc_sinkhorn": True,
                       "sparse_dense_oracle_max_abs": (sparse - dense).abs().max().item(),
                       "default_10_step_calls": counts, "consistency_test_euler_steps": 10,
                       "all_gradient_checks_passed": True},
            "large_models": [parameter_report(get_config(n)) for n in ("student30b", "student300b")]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("describe", "train", "infer", "test"))
    p.add_argument("--config", default="tiny", choices=("tiny", "tiny_teacher", "student30b", "student300b"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--text-length", type=int, default=100)
    p.add_argument("--image-size", type=int, help="Override square input resolution for train/infer (patch-divisible)")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--checkpoint")
    p.add_argument("--teacher-checkpoint")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--output")
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.command == "describe":
        result = {"environment": environment(), "configs": [parameter_report(get_config(n)) for n in ("tiny", "tiny_teacher", "student30b", "student300b")]}
    elif args.command == "test":
        result = run_tests(args.device, args.artifacts)
    elif args.command == "train":
        if args.dtype != "float32":
            p.error("This training reference uses float32; bf16 inference is supported")
        c = get_config(args.config)
        c = replace(c, image_size=args.image_size) if args.image_size else c
        _, result = train_dummy(c, device=args.device, steps=args.steps,
                      batch=args.batch_size, views=args.views, text_length=args.text_length,
                      checkpoint=args.checkpoint or str(Path(args.artifacts) / "student.pt"),
                      teacher_checkpoint=args.teacher_checkpoint, lr=args.learning_rate)
        result["environment"] = environment()
    else:
        torch.manual_seed(42)
        dtype = getattr(torch, args.dtype)
        if args.checkpoint:
            model, _ = load_checkpoint(args.checkpoint, args.device, dtype)
            c = model.config
            if args.image_size:
                c = replace(c, image_size=args.image_size)
                c.validate()
                model.config = model.backbone.c = model.backbone.vision.c = model.action.c = c
        else:
            c = get_config(args.config)
            c = replace(c, image_size=args.image_size) if args.image_size else c
            model = VLA(c).to(device=args.device, dtype=dtype)
        model.eval()
        inputs = dummy_inputs(c, args.batch_size, args.views, args.text_length, args.device, dtype)
        sync(args.device)
        start = time.perf_counter()
        if args.num_steps == 10:
            actions, observed_calls = checked_sample_actions(model, *inputs, num_steps=args.num_steps)
        else:
            actions, observed_calls = model.sample_actions(*inputs, num_steps=args.num_steps), None
        sync(args.device)
        result = {"environment": environment(), "config": asdict(c), "device": args.device, "dtype": args.dtype, "output_shape": list(actions.shape),
                  "finite": torch.isfinite(actions).all().item(), "seconds": time.perf_counter() - start,
                  "num_steps": args.num_steps, "observed_calls": observed_calls,
                  "action_example": actions[0, 0].float().tolist()}
    write_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "large_models", "configs")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
