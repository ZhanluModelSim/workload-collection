"""Omni20T — standalone 20T reference architecture for workload modeling.

Total parameters ~20T including ~4.93T Engram tables (~24.6%).
Derived from the fully featured Omni100T reference implementation, with:
  - 128 decoder layers: 16 prelude + 96 looped core + 16 coda
  - 1:7 global/SWA attention; d_model=8192; 64 query heads
  - 126 MoE layers, 2048 routed experts per layer, ~58.20M params/expert
  - 1 always-on shared expert + dynamic routed Top-15..23 (mean 19): 16..24 total
  - 75.7% routed FFN channel utilization, 25% repeat-core MoE
  - 16 Engram memory layers, 512-d tables with 37.6M rows each
  - full Tracer, KV cache, fast weights, MTP, diffusion drafter, multimodal encoders

Use `with torch.device("meta"): model = Omni20TForCausalLM(Omni20TConfig())`
for shape-only 20T modeling without allocating model weights. Run `python model.py`
for tiny CPU correctness checks, `python model.py --meta` for 20T workload metrics.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================================
# Config
# =============================================================================================
@dataclass
class Omni100TConfig:
    # ---- trunk ----
    vocab_size: int = 524288
    d_model: int = 8192
    n_layers: int = 128
    rope_theta: float = 1.0e7
    norm_eps: float = 1e-6

    # ---- attention ----
    n_heads: int = 64
    head_dim: int = 128
    global_every: int = 8            # exactly 1 global : 7 SWA in the 168-layer reference
    # SWA layers
    swa_window: int = 4096
    swa_kv_heads: int = 8
    swa_kv_share: int = 4            # consecutive SWA layers (same region) sharing one KV
    swa_spec_margin: int = 32        # extra SWA rows kept beyond the window so a verify block can be rolled back
    # global layers (MLA-style latent KV + block compression)
    q_latent_dim: int = 2048
    kv_latent_dim: int = 512
    rope_dim: int = 64
    global_kv_share: int = 4
    compress_block: int = 64
    dense_ctx_limit: int = 262144    # above this: compressed blocks + top-k selected blocks + local
    select_blocks: int = 1024        # selected raw blocks per query on the long-context path

    # ---- FFN / MoE ----
    # ~58.20M parameters per routed SwiGLU expert (3*8192*2368).
    # 126 MoE layers * 2048 experts gives ~15.017T routed MoE parameters.
    first_dense_layers: int = 2
    dense_ff: int = 28672
    n_experts: int = 2048
    expert_ff: int = 2368
    n_shared_experts: int = 1
    shared_ff: int = 2368
    k_min: int = 15                # routed experts; plus one always-on shared expert
    k_max: int = 23                # total experts activated ranges from 16 to 24
    k_avg: float = 19.0            # expected routed experts; average total = 19 + 1 = 20
    route_threshold: float = 0.5
    expert_channel_groups: int = 37  # 2368 FFN channels / 37 = 64 per group
    expert_channel_utilization: float = 28 / 37  # exactly 28/37 groups active per routed expert
    repeat_core_moe_ratio: float = 0.25       # later core passes, first pass executes all MoE


    # ---- conditional memory ----
    mem_every: int = 8               # layer i has a memory sublayer if (i+1) % mem_every == 0
    ngram_orders: Tuple[int, ...] = (2, 3)
    mem_heads: int = 8
    mem_dim: int = 512
    mem_rows: int = 37_600_000       # per (order, head); 16 layers -> ~4.93T table params
    fw_dim: int = 1024               # fast-weight matrix fw_dim x fw_dim per memory layer
    fw_chunk: int = 64

    # ---- multi-stream residual ----
    n_streams: int = 4
    sinkhorn_iters: int = 3

    # ---- looped depth ----
    core_start: int = 16
    core_end: int = 112
    max_loops: int = 4
    halt_threshold: float = 0.5
    expected_loops: float = 2.0      # E[#core passes] used on meta (halting is data-dependent)

    # ---- per-layer embeddings ----
    ple_dim: int = 256

    # ---- output heads ----
    mtp_depth: int = 2
    mtp_loss_weight: float = 0.3
    draft_layers: int = 4
    draft_d: int = 2048
    draft_heads: int = 16
    draft_ff: int = 8192
    draft_ctx: int = 64              # last N trunk hidden states fed to the drafter
    draft_steps: int = 4             # denoising steps per block
    draft_len: int = 16              # default block length (4-20)
    draft_own_head: bool = True      # own 4096->vocab head (else project up + share lm_head)

    # ---- encoders ----
    use_vision: bool = True
    vision_d: int = 1536
    vision_layers: int = 32
    vision_heads: int = 16
    vision_ff: int = 6144
    patch: int = 14
    img_size: int = 448              # 32x32 patches -> 2x2 merge -> 256 tokens / frame
    merge: int = 2
    use_audio: bool = True
    audio_d: int = 1280
    audio_layers: int = 24
    audio_heads: int = 20
    audio_ff: int = 5120
    n_mels: int = 128
    audio_stride: int = 4            # 100 mel frames/s -> 25 tokens/s
    use_action: bool = True
    action_patch_dim: int = 1024
    action_tokens: int = 64          # tokens per action/env step
    action_hidden: int = 4096

    # ---- precision for accounting (bits per element) ----
    weight_bits: float = 4.25        # MXFP4: 4-bit + 8-bit scale per 32
    act_bits: float = 8.0
    kv_bits: float = 8.0
    mem_bits: float = 8.0
    state_bits: float = 32.0         # fast-weight state

    init_std: float = 0.02

    # ------------------------------------------------------------------ layer layout helpers
    def is_global(self, i: int) -> bool:
        return (i + 1) % self.global_every == 0

    def is_mem(self, i: int) -> bool:
        return (i + 1) % self.mem_every == 0

    def is_moe(self, i: int) -> bool:
        return i >= self.first_dense_layers

    def region(self, i: int) -> int:
        return 0 if i < self.core_start else (1 if i < self.core_end else 2)

    def kv_writer(self, i: int) -> int:
        """Index of the layer whose KV cache layer i reads (itself if it writes)."""
        g = self.is_global(i)
        same = [j for j in range(self.n_layers)
                if self.is_global(j) == g and self.region(j) == self.region(i)]
        share = self.global_kv_share if g else self.swa_kv_share
        p = same.index(i)
        return same[(p // share) * share]

    @property
    def max_order(self) -> int:
        return max(self.ngram_orders)

    @property
    def routed_expert_params(self) -> int:
        return 3 * self.d_model * self.expert_ff

    @property
    def routed_expert_count(self) -> int:
        return (self.n_layers - self.first_dense_layers) * self.n_experts

    def validate_reference(self) -> None:
        """Check the architectural assumptions used by the reference workload model."""
        assert self.n_layers > self.first_dense_layers
        # Enforce the reference architecture's exact 1:7 mix (not just near 12.5%).
        assert sum(self.is_global(i) for i in range(self.n_layers)) * 8 == self.n_layers
        assert 0 <= self.core_start < self.core_end <= self.n_layers
        assert self.n_heads * self.head_dim == self.d_model
        assert self.n_heads % self.swa_kv_heads == 0
        assert 1 <= self.k_min <= self.k_avg <= self.k_max <= self.n_experts
        assert self.mem_every > 0 and self.compress_block > 0
        assert 1 <= self.expected_loops <= self.max_loops
        assert self.routed_expert_params > 0
        assert 0.0 <= self.repeat_core_moe_ratio <= 1.0
        assert self.expert_ff % self.expert_channel_groups == 0
        assert 0.0 < self.expert_channel_utilization <= 1.0

    # ------------------------------------------------------------------ presets
    @classmethod
    def reference_20t(cls) -> "Omni100TConfig":
        return cls()

    @classmethod
    def reference_100t(cls) -> "Omni100TConfig":
        """Original 100T preset for direct workload comparisons."""
        return cls(
            d_model=16384, n_layers=168, n_heads=128,
            q_latent_dim=4096, kv_latent_dim=1024,
            dense_ff=57344, expert_ff=4096, shared_ff=4096,
            expert_channel_groups=16, expert_channel_utilization=0.75,
            mem_dim=1024, mem_rows=91_100_000, fw_dim=2048,
            core_start=24, core_end=144,
            draft_d=4096, draft_heads=32, draft_ff=16384,
        )

    @classmethod
    def tiny(cls) -> "Omni100TConfig":
        return cls(
            vocab_size=1000, d_model=64, n_layers=16, rope_theta=1e4,
            n_heads=4, head_dim=16, global_every=8,
            swa_window=8, swa_kv_heads=2, swa_kv_share=2, swa_spec_margin=8,
            q_latent_dim=64, kv_latent_dim=32, rope_dim=8, global_kv_share=2,
            compress_block=4, dense_ctx_limit=24, select_blocks=2,
            first_dense_layers=2, dense_ff=128, n_experts=8, expert_ff=32,
            n_shared_experts=1, shared_ff=32, k_min=1, k_max=3, k_avg=2.0, route_threshold=0.5,
            expert_channel_groups=4, expert_channel_utilization=0.75,
            repeat_core_moe_ratio=0.25,
            mem_every=4, ngram_orders=(2, 3), mem_heads=2, mem_dim=16, mem_rows=997,
            fw_dim=16, fw_chunk=4, n_streams=4,
            core_start=4, core_end=12, max_loops=3,
            ple_dim=8, mtp_depth=2, draft_layers=2, draft_d=32, draft_heads=2, draft_ff=64,
            draft_ctx=8, draft_steps=2, draft_len=4,
            vision_d=32, vision_layers=2, vision_heads=2, vision_ff=64, patch=4, img_size=16,
            audio_d=32, audio_layers=2, audio_heads=2, audio_ff=64, n_mels=16,
            action_patch_dim=16, action_tokens=4, action_hidden=32,
        )


# =============================================================================================
# Tracer: op-level accounting
# =============================================================================================
_TRACER: Optional["Tracer"] = None

RECORD_FIELDS = ("phase", "name", "op", "flops", "weight_bytes", "act_bytes", "kv_read",
                 "kv_write", "pool_read", "pool_write", "state_bytes", "a2a_bytes", "mult", "shape")
NUM_FIELDS = ("flops", "weight_bytes", "act_bytes", "kv_read", "kv_write", "pool_read",
              "pool_write", "state_bytes", "a2a_bytes")


class Tracer:
    """Collects op records. Use:  tr = Tracer(cfg);  with tr.run("prefill"): model(...)
    Records made under `_trace_scale(f)` have all numeric fields multiplied by f (`mult` = f);
    used to charge expected (fractional) repetitions, e.g. later passes of the looped core."""

    def __init__(self, cfg: Omni100TConfig):
        self.cfg = cfg
        self.records: List[dict] = []
        self.phase = ""
        self.scale = 1.0

    @contextlib.contextmanager
    def run(self, phase: str = ""):
        global _TRACER
        prev, old = _TRACER, self.phase
        _TRACER, self.phase = self, phase
        try:
            yield self
        finally:
            _TRACER, self.phase = prev, old

    def add(self, **kw):
        r = {k: 0.0 for k in RECORD_FIELDS}
        r.update(phase=self.phase, name="", op="", shape="")
        r.update(kw)
        if self.scale != 1.0:
            for f in NUM_FIELDS:
                r[f] = r[f] * self.scale
        r["mult"] = self.scale
        self.records.append(r)

    # ---- aggregation ----
    @staticmethod
    def component(name: str, op: str) -> str:
        n = name
        if "encoders" in n: return "encoders"
        if "drafter" in n: return "drafter"
        if n.startswith("mtp"): return "mtp"
        if "lm_head" in n: return "lm_head"
        if op == "moe_experts": return "moe_experts"
        if ".router" in n: return "moe_router"
        if ".shared" in n: return "moe_shared"
        if ".ffn" in n: return "dense_ffn"
        if ".mem." in n or n.endswith(".mem"): return "cond_memory"
        if ".attn." in n or n.endswith(".attn"): return "attention"
        if "mix" in n: return "residual_mix"
        if "ple" in n or "embed" in n: return "embedding"
        return "other"

    def summary(self, by: str = "component", phase: Optional[str] = None) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        num = list(NUM_FIELDS)
        for r in self.records:
            if phase is not None and r["phase"] != phase:
                continue
            key = {"component": self.component(r["name"], r["op"]), "op": r["op"],
                   "phase": r["phase"], "all": "total"}[by]
            acc = out.setdefault(key, {f: 0.0 for f in num})
            for f in num:
                acc[f] += r[f]
        for acc in out.values():
            acc["hbm_bytes"] = (acc["weight_bytes"] + acc["act_bytes"] + acc["kv_read"]
                                + acc["kv_write"] + acc["state_bytes"])
            acc["pool_bytes"] = acc["pool_read"] + acc["pool_write"]
            acc["intensity"] = acc["flops"] / max(acc["hbm_bytes"], 1.0)
        return out

    def totals(self, phase: Optional[str] = None) -> dict:
        return self.summary("all", phase).get("total", {})

    def to_csv(self, path: str):
        import csv
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(RECORD_FIELDS))
            w.writeheader()
            w.writerows(self.records)

    def to_json(self, path: str):
        import json
        with open(path, "w") as f:
            json.dump(self.records, f)


def _rec(name: str, op: str, **kw):
    if _TRACER is not None:
        _TRACER.add(name=name, op=op, **kw)


def _tracing() -> bool:
    return _TRACER is not None


@contextlib.contextmanager
def _trace_scale(f: float):
    """Multiply every record made inside this block by f (no-op when not tracing)."""
    tr = _TRACER
    if tr is None:
        yield
        return
    old = tr.scale
    tr.scale = old * f
    try:
        yield
    finally:
        tr.scale = old


def _nb(n: float, bits: float) -> float:
    return float(n) * bits / 8.0


def annotate(model: nn.Module):
    """Give every submodule its dotted name (used in trace records)."""
    for n, m in model.named_modules():
        m._tname = n


# =============================================================================================
# Basic layers
# =============================================================================================
class Linear(nn.Linear):
    def __init__(self, cfg: Omni100TConfig, i: int, o: int, bias: bool = False):
        super().__init__(i, o, bias=bias)
        self.cfg = cfg

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if _tracing():
            T = x.numel() // self.in_features
            c = self.cfg
            _rec(getattr(self, "_tname", ""), "gemm",
                 flops=2.0 * T * self.in_features * self.out_features,
                 weight_bytes=_nb(self.weight.numel(), c.weight_bits),
                 act_bytes=_nb(T * (self.in_features + self.out_features), c.act_bits),
                 shape=f"[{T}x{self.in_features}]x[{self.in_features}x{self.out_features}]")
        return y


class Embed(nn.Embedding):
    def __init__(self, cfg: Omni100TConfig, n: int, d: int):
        super().__init__(n, d)
        self.cfg = cfg
        nn.init.normal_(self.weight, std=cfg.init_std)

    def forward(self, ids):
        y = super().forward(ids)
        if _tracing():
            _rec(getattr(self, "_tname", ""), "embed_lookup",
                 weight_bytes=_nb(ids.numel() * self.embedding_dim, self.cfg.weight_bits),
                 act_bytes=_nb(ids.numel() * self.embedding_dim, self.cfg.act_bits),
                 shape=f"{list(ids.shape)}->{self.embedding_dim}")
        return y


class RMSNorm(nn.Module):
    def __init__(self, cfg: Omni100TConfig, d: int):
        super().__init__()
        self.cfg, self.eps = cfg, cfg.norm_eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        if _tracing():
            _rec(getattr(self, "_tname", ""), "norm", flops=4.0 * x.numel(),
                 act_bytes=_nb(2 * x.numel(), self.cfg.act_bits))
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [..., T, D], pos [T]."""
    D = x.shape[-1]
    half = D // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    ang = pos.to(torch.float32)[:, None] * freqs[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)


def _sum_min(n: int, w: Optional[int]) -> float:
    """sum_{i=1..n} min(w, i)  (w=None -> no cap)."""
    if w is None or n <= w:
        return n * (n + 1) / 2.0
    return w * (w + 1) / 2.0 + (n - w) * w


def _floor_sum(n: int, m: int) -> float:
    """sum_{i=1..n} floor(i / m)."""
    if n <= 0:
        return 0.0
    q, r = divmod(n, m)
    return m * q * (q - 1) / 2.0 + q * (r + 1)


class SwiGLU(nn.Module):
    def __init__(self, cfg, d, ff):
        super().__init__()
        self.w1, self.w3, self.w2 = Linear(cfg, d, ff), Linear(cfg, d, ff), Linear(cfg, ff, d)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# =============================================================================================
# KV / state cache
# =============================================================================================
class Cache:
    """Per-sequence-batch inference state.
    kv[writer_layer]: global -> {c [B,L,dl], kr [B,L,dr], cb [B,L//blk,dl+dr]};
                      swa    -> {k,v [B,Hkv,<=W+margin,hd]}
    fw[mem_layer]   : {S [B,f,f] fp32 (committed at chunk boundaries),
                       pk/pu [B,P,f] fp32 (keys / delta-rule updates u of the P pending tokens)}
    ids_tail        : last (max_order-1) token ids for n-gram hashing.

    Speculative decoding:
        cache.snapshot()                    # before the verify pass
        logits = model.verify(block, cache) # exactly ONE forward call
        cache.rollback(cfg, keep)           # keep the first `keep` tokens of the block (0..T)
      or cache.release() to accept the whole block without rebuilding anything.
    """

    def __init__(self):
        self.len = 0
        self.kv: Dict[int, dict] = {}
        self.fw: Dict[int, dict] = {}
        self.ids_tail: Optional[torch.Tensor] = None
        self.track = False              # True between snapshot() and rollback()/release()
        self._undo: Optional[dict] = None

    @classmethod
    def fake(cls, cfg: Omni100TConfig, batch: int, ctx: int, device="meta",
             dtype=torch.float32) -> "Cache":
        """A cache 'holding' `ctx` tokens of history (meta tensors: shapes only)."""
        c, B = cls(), batch
        c.len = ctx
        kw = dict(device=device, dtype=dtype)
        for i in range(cfg.n_layers):
            if cfg.kv_writer(i) != i:
                continue
            if cfg.is_global(i):
                c.kv[i] = dict(c=torch.empty(B, ctx, cfg.kv_latent_dim, **kw),
                               kr=torch.empty(B, ctx, cfg.rope_dim, **kw),
                               cb=torch.empty(B, ctx // cfg.compress_block,
                                              cfg.kv_latent_dim + cfg.rope_dim, **kw))
            else:
                L = min(ctx, cfg.swa_window + cfg.swa_spec_margin)
                c.kv[i] = dict(k=torch.empty(B, cfg.swa_kv_heads, L, cfg.head_dim, **kw),
                               v=torch.empty(B, cfg.swa_kv_heads, L, cfg.head_dim, **kw))
        P = ctx % cfg.fw_chunk
        f32 = dict(device=device, dtype=torch.float32)
        for i in range(cfg.n_layers):
            if cfg.is_mem(i):
                c.fw[i] = dict(S=torch.empty(B, cfg.fw_dim, cfg.fw_dim, **f32),
                               pk=torch.empty(B, P, cfg.fw_dim, **f32),
                               pu=torch.empty(B, P, cfg.fw_dim, **f32))
        c.ids_tail = torch.empty(B, cfg.max_order - 1, dtype=torch.long, device=device)
        return c

    def end_step(self, cfg: Omni100TConfig, T: int):
        self.len += T
        keep = cfg.swa_window + cfg.swa_spec_margin
        for i, st in self.kv.items():
            if "k" in st:
                st["k"] = st["k"][:, :, -keep:]
                st["v"] = st["v"][:, :, -keep:]
        if self.track:
            self._undo["calls"] += 1
            self._undo["T"] = T

    # ---------------------------------------------------------------- speculative decoding
    def snapshot(self):
        """Start a speculative step. The next forward call can then be partially undone."""
        self.track = True
        self._undo = dict(len=self.len, calls=0, T=0, ids_ctx=None)

    def release(self):
        """Accept everything since snapshot() (drop undo info, no recompute)."""
        self.track, self._undo = False, None
        for st in self.fw.values():
            st.pop("_undo", None)

    def rollback(self, cfg: Omni100TConfig, keep: int):
        """Keep only the first `keep` tokens of the forward call made since snapshot()."""
        u = self._undo
        assert self.track and u is not None, "rollback() without snapshot()"
        assert u["calls"] == 1, f"rollback supports exactly one forward call after snapshot (got {u['calls']})"
        T = u["T"]
        assert 0 <= keep <= T, (keep, T)
        drop, new_len = T - keep, u["len"] + keep
        for i, st in self.kv.items():
            if "c" in st:                                           # global latent KV + block summaries
                st["c"], st["kr"] = st["c"][:, :new_len], st["kr"][:, :new_len]
                st["cb"] = st["cb"][:, :new_len // cfg.compress_block]
            elif drop:                                              # SWA ring (kept with margin)
                Lk = st["k"].shape[2]
                assert Lk - drop >= min(new_len, cfg.swa_window), \
                    "swa_spec_margin too small for this verify block"
                st["k"], st["v"] = st["k"][:, :, :Lk - drop], st["v"][:, :, :Lk - drop]
        C = cfg.fw_chunk
        for i, st in self.fw.items():
            ud = st.pop("_undo", None)
            if ud is None:
                continue
            K, U, S = ud["K"], ud["U"], ud["S0"]
            n = ud["P"] + keep
            n_full = (n // C) * C
            for lo in range(0, n_full, C):                          # re-commit chunks completed by kept tokens
                S = S + U[:, lo:lo + C].transpose(1, 2) @ K[:, lo:lo + C]
            st.update(S=S, pk=K[:, n_full:n], pu=U[:, n_full:n])
            if _tracing() and n_full:
                B, f = S.shape[0], cfg.fw_dim
                _rec(f"model.layers.{i}.mem.fw_rollback", "fast_weight",
                     flops=2.0 * B * n_full * f * f,
                     state_bytes=_nb((n_full // C + 1) * B * f * f + 2 * B * n_full * f, cfg.state_bits),
                     shape=f"recommit {n_full // C} chunk(s)")
        m1 = cfg.max_order - 1
        self.ids_tail = u["ids_ctx"][:, keep:keep + m1]           # ids_ctx = [old tail (m1) | T new]
        self.len = new_len
        self.track, self._undo = False, None


@dataclass
class StepCtx:
    pos: torch.Tensor
    cache: Cache
    ids_ctx: torch.Tensor      # [B, max_order-1 + T]
    ple: torch.Tensor          # [B, T, n_layers, ple_dim]


# =============================================================================================
# Attention
# =============================================================================================
class GlobalAttention(nn.Module):
    """Dense global attention with MLA-style latent KV (absorbed form), block compression for
    >dense_ctx_limit contexts, and layer-shared KV (only the writer layer projects KV)."""

    def __init__(self, cfg: Omni100TConfig, idx: int):
        super().__init__()
        self.cfg, self.idx, self.writer = cfg, idx, cfg.kv_writer(idx)
        H, hd, dl, dr = cfg.n_heads, cfg.head_dim, cfg.kv_latent_dim, cfg.rope_dim
        self.wq_a = Linear(cfg, cfg.d_model, cfg.q_latent_dim)
        self.q_norm = RMSNorm(cfg, cfg.q_latent_dim)
        self.wq_b = Linear(cfg, cfg.q_latent_dim, H * (hd + dr))
        self.w_uk = nn.Parameter(torch.empty(H, hd, dl))
        self.w_uv = nn.Parameter(torch.empty(H, dl, hd))
        nn.init.normal_(self.w_uk, std=cfg.init_std)
        nn.init.normal_(self.w_uv, std=cfg.init_std)
        self.wo = Linear(cfg, H * hd, cfg.d_model)
        if self.writer == idx:
            self.wkv_a = Linear(cfg, cfg.d_model, dl + dr)
            self.kv_norm = RMSNorm(cfg, dl)
            self.pool_w = nn.Parameter(torch.zeros(cfg.compress_block))

    def _update_blocks(self, st, B):
        c = self.cfg
        blk = c.compress_block
        K = torch.cat([st["c"], st["kr"]], -1)
        n_done, n_full = st["cb"].shape[1], K.shape[1] // blk
        if n_full > n_done:
            Kb = K[:, n_done * blk:n_full * blk].reshape(B, n_full - n_done, blk, K.shape[-1])
            new = torch.einsum("bnkd,k->bnd", Kb, torch.softmax(self.pool_w.float(), 0).to(K.dtype))
            st["cb"] = torch.cat([st["cb"], new], 1)
            if _tracing():
                _rec(self._tname + ".compress", "kv_compress",
                     flops=2.0 * Kb.numel(),
                     kv_read=_nb(Kb.numel(), c.kv_bits), kv_write=_nb(new.numel(), c.kv_bits))

    def forward(self, x, ctx: StepCtx, write: bool):
        c = self.cfg
        B, T, _ = x.shape
        H, hd, dl, dr = c.n_heads, c.head_dim, c.kv_latent_dim, c.rope_dim
        pos, cache = ctx.pos, ctx.cache

        q = self.wq_b(self.q_norm(self.wq_a(x))).view(B, T, H, hd + dr).transpose(1, 2)
        q_nope, q_pe = q.split([hd, dr], -1)
        q_pe = rope(q_pe, pos, c.rope_theta)
        q_lat = torch.einsum("bhtd,hdl->bhtl", q_nope, self.w_uk)
        qq = torch.cat([q_lat, q_pe], -1)                                # [B,H,T,dl+dr]

        st = cache.kv.setdefault(self.writer, {})
        if write:
            kv = self.wkv_a(x)
            cn, kr = kv.split([dl, dr], -1)
            cn = self.kv_norm(cn)
            kr = rope(kr, pos, c.rope_theta)
            if "c" not in st:
                st["c"], st["kr"] = cn[:, :0], kr[:, :0]
                st["cb"] = x.new_zeros(B, 0, dl + dr)
            st["c"] = torch.cat([st["c"], cn], 1)
            st["kr"] = torch.cat([st["kr"], kr], 1)
            if _tracing():
                _rec(self._tname + ".kv_append", "kv_write", kv_write=_nb(B * T * (dl + dr), c.kv_bits))
            self._update_blocks(st, B)

        Cl, Kr, Cb = st["c"], st["kr"], st["cb"]
        L = Cl.shape[1]
        P = L - T
        Dk = dl + dr
        long_ctx = L > c.dense_ctx_limit
        # ---- accounting (same formula for real & meta) ----
        # Query at position p sees n = p+1 keys. Queries with n <= dense_ctx_limit take the dense
        # path even when L exceeds the limit (matches the compute below), the rest take the long
        # path: n//blk compressed blocks + <= select_blocks*blk selected raw keys + swa_window local.
        # Dense queries: two mathematically equivalent execution forms, charge the cheaper one:
        #  absorbed : q absorbed into latent space, attend over [dl+dr] keys   (cheap for decode)
        #  expanded : up-project cached latents to per-head K/V, attend over hd (cheap for prefill)
        # Long-path queries: absorbed form only. Compute below always uses the absorbed form.
        if _tracing():
            blk, W, lim = c.compress_block, c.swa_window, c.dense_ctx_limit
            S_raw = c.select_blocks * blk + W
            d_hi = min(P + T, lim)
            Td = max(d_hi - P, 0)                                   # dense-path queries
            Tl = T - Td                                             # long-path queries
            eff_d = (_sum_min(d_hi, None) - _sum_min(P, None)) if Td else 0.0
            a_l = max(P, lim)                                       # long queries: n in (a_l, P+T]
            eff_l = ((_floor_sum(P + T, blk) - _floor_sum(a_l, blk))
                     + (_sum_min(P + T, S_raw) - _sum_min(a_l, S_raw))) if Tl else 0.0
            # dense part
            form = "absorbed"
            proj = 2.0 * 2 * B * Td * H * hd * dl
            attn = 2.0 * B * H * eff_d * (Dk + dl)
            if Td:
                exp_proj = 2.0 * 2 * B * d_hi * dl * H * hd
                exp_attn = 2.0 * B * H * eff_d * (hd + dr + hd)
                if exp_proj + exp_attn < proj + attn:
                    form, proj, attn = "expanded", exp_proj, exp_attn
            # long part (absorbed)
            proj += 2.0 * 2 * B * Tl * H * hd * dl
            attn += 2.0 * B * H * eff_l * (Dk + dl)
            # KV bytes read: dense queries stream raw latents up to d_hi; long queries stream the
            # block summaries plus (at most) the union of their selected/local raw rows.
            raw = d_hi if Td else 0
            if Tl:
                raw += min(L, Tl * S_raw + Tl - 1)
            kv_rows = min(raw, L) + ((L // blk) if Tl else 0)
            kv_r = B * kv_rows * Dk
            _rec(self._tname + ".kv_updown", "gemm", flops=proj,
                 weight_bytes=_nb(self.w_uk.numel() + self.w_uv.numel(), c.weight_bits),
                 act_bytes=_nb(B * T * H * 2 * (hd + dl), c.act_bits), shape=form)
            _rec(self._tname + ".core", "attn", flops=attn,
                 kv_read=_nb(kv_r, c.kv_bits),
                 act_bytes=_nb(B * T * H * (Dk + dl), c.act_bits),
                 shape=f"B{B} H{H} Tq{T} (dense {Td} {form}, long {Tl}) L{L}")

        if x.is_meta:
            o_lat = x.new_empty(B, H, T, dl)
        else:
            scale = 1.0 / math.sqrt(hd + dr)
            K = torch.cat([Cl, Kr], -1)                                       # [B,L,Dk]
            jpos = torch.arange(L, device=x.device)
            causal = jpos[None, :] <= pos[:, None]                            # [T,L]
            if not long_ctx:
                Kx = K[:, None].expand(B, H, L, Dk)
                Vx = Cl[:, None].expand(B, H, L, dl)
                o_lat = F.scaled_dot_product_attention(qq, Kx, Vx, attn_mask=causal, scale=scale)
            else:
                blk = c.compress_block
                Nb = Cb.shape[1]
                blk_end = (torch.arange(Nb, device=x.device) + 1) * blk - 1
                # queries whose own prefix still fits the dense limit stay dense (keeps the
                # result independent of how the sequence is chunked into forward calls)
                dense_q = (pos + 1) <= c.dense_ctx_limit                       # [T]
                cmask = (blk_end[None, :] <= pos[:, None]) & ~dense_q[:, None]  # [T,Nb]
                sc = torch.einsum("bhtd,bnd->btn", qq, Cb) / H
                sc = sc.masked_fill(~cmask[None], float("-inf"))
                k_sel = min(c.select_blocks, Nb)
                sel = torch.zeros(B, T, Nb, dtype=torch.bool, device=x.device)
                if k_sel > 0:
                    sel.scatter_(-1, sc.topk(k_sel, -1).indices, True)
                sel = sel & cmask[None]
                jblk = (jpos // blk).clamp(max=max(Nb - 1, 0))
                raw_sel = sel.gather(-1, jblk[None, None].expand(B, T, L)) & (jpos < Nb * blk)[None, None]
                local = (pos[:, None] - jpos[None, :]) < c.swa_window
                rmask = causal[None] & (raw_sel | local[None] | dense_q[None, :, None])  # [B,T,L]
                mask = torch.cat([cmask[None].expand(B, T, Nb), rmask], -1)[:, None]
                Kall = torch.cat([Cb, K], 1)[:, None].expand(B, H, Nb + L, Dk)
                Vall = torch.cat([Cb[..., :dl], Cl], 1)[:, None].expand(B, H, Nb + L, dl)
                o_lat = F.scaled_dot_product_attention(qq, Kall, Vall, attn_mask=mask, scale=scale)

        o = torch.einsum("bhtl,hld->bhtd", o_lat, self.w_uv)
        return self.wo(o.transpose(1, 2).reshape(B, T, H * hd))


class SWAttention(nn.Module):
    def __init__(self, cfg: Omni100TConfig, idx: int):
        super().__init__()
        self.cfg, self.idx, self.writer = cfg, idx, cfg.kv_writer(idx)
        H, Hk, hd = cfg.n_heads, cfg.swa_kv_heads, cfg.head_dim
        self.wq = Linear(cfg, cfg.d_model, H * hd)
        self.wo = Linear(cfg, H * hd, cfg.d_model)
        if self.writer == idx:
            self.wk = Linear(cfg, cfg.d_model, Hk * hd)
            self.wv = Linear(cfg, cfg.d_model, Hk * hd)

    def forward(self, x, ctx: StepCtx, write: bool):
        c = self.cfg
        B, T, _ = x.shape
        H, Hk, hd, W = c.n_heads, c.swa_kv_heads, c.head_dim, c.swa_window
        pos, cache = ctx.pos, ctx.cache
        q = rope(self.wq(x).view(B, T, H, hd).transpose(1, 2), pos, c.rope_theta)
        st = cache.kv.setdefault(self.writer, {})
        if write:
            k = rope(self.wk(x).view(B, T, Hk, hd).transpose(1, 2), pos, c.rope_theta)
            v = self.wv(x).view(B, T, Hk, hd).transpose(1, 2)
            if "k" not in st:
                st["k"], st["v"] = k[:, :, :0], v[:, :, :0]
            st["k"] = torch.cat([st["k"], k], 2)
            st["v"] = torch.cat([st["v"], v], 2)
            if _tracing():
                _rec(self._tname + ".kv_append", "kv_write", kv_write=_nb(B * T * 2 * Hk * hd, c.kv_bits))
        K, V = st["k"], st["v"]
        Lk = K.shape[2]
        P = cache.len
        if _tracing():
            eff = _sum_min(P + T, W) - _sum_min(P, W)
            rows = min(Lk, min(P, W - 1) + T)          # rows actually inside some query's window
            _rec(self._tname + ".core", "attn", flops=2.0 * B * H * eff * 2 * hd,
                 kv_read=_nb(B * rows * 2 * Hk * hd, c.kv_bits),
                 act_bytes=_nb(B * T * H * 2 * hd, c.act_bits),
                 shape=f"B{B} H{H} Tq{T} Lk{Lk} W{W}")
        if x.is_meta:
            o = x.new_empty(B, H, T, hd)
        else:
            total = P + T
            kpos = torch.arange(total - Lk, total, device=x.device)
            mask = (kpos[None, :] <= pos[:, None]) & ((pos[:, None] - kpos[None, :]) < W)
            rep = H // Hk
            o = F.scaled_dot_product_attention(q, K.repeat_interleave(rep, 1),
                                               V.repeat_interleave(rep, 1), attn_mask=mask)
        return self.wo(o.transpose(1, 2).reshape(B, T, H * hd))


# =============================================================================================
# MoE with threshold-based dynamic top-k
# =============================================================================================
class MoE(nn.Module):
    """Top-K routed SwiGLU MoE with real structured channel-group selection.

    All expert weights are retained. For each token and selected expert only the
    highest-scoring channel groups are evaluated (not a full GEMM + masked output).
    The same token-level group scores are shared across its selected experts; this
    is a lightweight architectural reference, not a fused production GPU kernel.
    """
    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        self.cfg = cfg
        E, d, ff = cfg.n_experts, cfg.d_model, cfg.expert_ff
        self.router = Linear(cfg, d, E)
        self.channel_router = Linear(cfg, d, cfg.expert_channel_groups)
        self.route_bias = nn.Parameter(torch.zeros(E))
        self.w_gate = nn.Parameter(torch.empty(E, ff, d))
        self.w_up = nn.Parameter(torch.empty(E, ff, d))
        self.w_down = nn.Parameter(torch.empty(E, d, ff))
        for w in (self.w_gate, self.w_up, self.w_down):
            nn.init.normal_(w, std=cfg.init_std)
        self.shared = nn.ModuleList([SwiGLU(cfg, d, cfg.shared_ff) for _ in range(cfg.n_shared_experts)])

    def forward(self, x):
        c = self.cfg
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        N, d, E, ff = x2.shape[0], c.d_model, c.n_experts, c.expert_ff
        scores = torch.sigmoid(self.router(x2).float())
        group_scores = self.channel_router(x2).float()
        G = c.expert_channel_groups
        ng = max(1, min(G, round(G * c.expert_channel_utilization)))
        active_frac = ng / G
        group_width = ff // G
        if x.is_meta:
            k = c.k_avg
            touched = E * (1.0 - (1.0 - k / E) ** N)
            routed = N * k
            out = x2.new_empty(N, d)
            # Uniform expectation of the group union across tokens routed to a given expert.
            touched_groups = E * G * (1.0 - (1.0 - (k / E) * active_frac) ** N)
        else:
            vals_b, idx = (scores + self.route_bias).topk(c.k_max, -1)
            vals = scores.gather(-1, idx)
            keep = vals >= c.route_threshold
            keep[:, :c.k_min] = True
            w = vals * keep
            w = (w / w.sum(-1, keepdim=True)).to(x2.dtype)
            selected_groups = group_scores.topk(ng, -1).indices
            mask = torch.zeros(N, G, dtype=torch.bool, device=x2.device)
            mask.scatter_(1, selected_groups, True)
            out = torch.zeros_like(x2)
            used = idx[keep].unique()
            touched_groups = 0
            for e in used.tolist():
                rows, slot = ((idx == e) & keep).nonzero(as_tuple=True)
                xe = x2[rows]
                me = mask[rows]
                # Only selected contiguous channel groups enter the matmuls.
                # A fused implementation would pack selected groups and process them together.
                for g in me.any(0).nonzero(as_tuple=True)[0].tolist():
                    local = me[:, g].nonzero(as_tuple=True)[0]
                    touched_groups += 1
                    rr = rows[local]
                    xx = xe[local]
                    lo, hi = g * group_width, (g + 1) * group_width
                    gate = F.linear(xx, self.w_gate[e, lo:hi])
                    up = F.linear(xx, self.w_up[e, lo:hi])
                    yy = F.linear(F.silu(gate) * up, self.w_down[e, :, lo:hi])
                    out.index_add_(0, rr, yy * w[rr, slot[local], None])
            touched, routed = float(used.numel()), float(keep.sum())
        if _tracing():
            exp_params = 3 * d * ff
            _rec(self._tname + ".experts", "moe_experts",
                 flops=2.0 * routed * exp_params * active_frac,
                 weight_bytes=_nb(touched_groups * 3 * d * group_width, c.weight_bits),
                 act_bytes=_nb(routed * (2 * d + 3 * ff * active_frac), c.act_bits),
                 a2a_bytes=_nb(2 * routed * d, c.act_bits),
                 shape=f"N{N} k{routed / max(N, 1):.2f} E{E} "
                       f"groups{ng}/{G} touched_groups{touched_groups:.0f}")
        for s in self.shared:
            out = out + s(x2)
        return out.view(shp)


# =============================================================================================
# Conditional memory: Engram-style n-gram lookup + per-session fast weights
# =============================================================================================
class MemoryLayer(nn.Module):
    def __init__(self, cfg: Omni100TConfig, idx: int):
        super().__init__()
        self.cfg, self.idx = cfg, idx
        O, Hm, Dm, R = len(cfg.ngram_orders), cfg.mem_heads, cfg.mem_dim, cfg.mem_rows
        self.table = nn.Parameter(torch.empty(O * Hm * R, Dm))
        nn.init.normal_(self.table, std=cfg.init_std)
        g = torch.Generator().manual_seed(1234 + idx)
        mult = torch.randint(1, 2 ** 30, (O, Hm), generator=g) * 2 + 1
        add = torch.randint(0, 2 ** 30, (O, Hm), generator=g)
        self.register_buffer("mult", mult.to(self.table.device), persistent=False)
        self.register_buffer("add", add.to(self.table.device), persistent=False)
        din = O * Hm * Dm
        self.wk = Linear(cfg, din, cfg.d_model)
        self.wv = Linear(cfg, din, cfg.d_model)
        self.gate_nx = RMSNorm(cfg, cfg.d_model)
        self.gate_nk = RMSNorm(cfg, cfg.d_model)
        f = cfg.fw_dim
        self.fw_q, self.fw_k, self.fw_v = Linear(cfg, cfg.d_model, f), Linear(cfg, cfg.d_model, f), Linear(cfg, cfg.d_model, f)
        self.fw_b = Linear(cfg, cfg.d_model, 1)
        self.fw_o = Linear(cfg, f, cfg.d_model)

    def _lookup(self, ids_ctx, T):
        c = self.cfg
        m1 = c.max_order - 1
        R, Hm = c.mem_rows, c.mem_heads
        MOD = 2 ** 31 - 1
        idx_all, valid_all = [], []
        for oi, o in enumerate(c.ngram_orders):
            hv = torch.zeros_like(ids_ctx[:, m1:m1 + T])
            valid = torch.ones_like(hv, dtype=torch.bool)
            for j in range(o):
                g = ids_ctx[:, m1 - j:m1 - j + T]
                valid = valid & (g >= 0)
                hv = (hv * 1000003 + g.clamp(min=0) + 1) % MOD
            for h in range(Hm):
                idx_all.append((hv * self.mult[oi, h] + self.add[oi, h]) % R + (oi * Hm + h) * R)
                valid_all.append(valid)
        idx = torch.stack(idx_all, -1)                        # [B,T,O*Hm]
        valid = torch.stack(valid_all, -1)
        emb = F.embedding(idx, self.table) * valid[..., None].to(self.table.dtype)
        if _tracing():
            n = idx.numel() * c.mem_dim
            _rec(self._tname + ".lookup", "mem_lookup", pool_read=_nb(n, c.mem_bits),
                 act_bytes=_nb(n, c.act_bits), shape=f"{list(idx.shape)}x{c.mem_dim}")
        return emb.flatten(-2)

    # ---- per-session fast weights: exact delta rule, chunkwise-parallel (WY/UT) form ----------
    #   S_t = S_{t-1} + u_t k_t^T,   u_t = b_t (v_t - S_{t-1} k_t),   o_t = S_t q_t
    # Within a chunk starting from committed state S_c (rows are tokens):
    #   (I + tril_strict(diag(b) K K^T)) U = diag(b) (V - K S_c^T)
    #   O = Q S_c^T + tril(Q K^T) U,           S_next = S_c + U^T K
    # S is committed only at chunk boundaries; the P tokens of an unfinished chunk are kept as
    # (k, u) rows. u depends only on S_c and earlier tokens, so pending rows stay valid and the
    # result is independent of how the sequence is split into forward calls.
    def _fw_account(self, B: int, P: int, T: int, n_commit: int, track: bool):
        c = self.cfg
        f, C = c.fw_dim, c.fw_chunk
        n0 = min(C, P + T) - P                                     # new tokens in the first chunk
        rest = T - n0
        segs = [(P, n0)] + [(0, C)] * (rest // C) + ([(0, rest % C)] if rest % C else [])
        rd = up = 0.0
        for p, n in segs:
            rd += 2.0 * B * n * f * f + 4.0 * B * n * p * f + 4.0 * B * n * n * f   # Q S^T, Q Kp^T Up, Q Kn^T Un
            up += 2.0 * B * n * f * f + 4.0 * B * n * p * f + 3.0 * B * n * n * f   # K S^T, Kn Kp^T Up, A, solve
        up += 2.0 * B * n_commit * C * f * f                        # S += U^T K per committed chunk
        rem = (P + T) % C
        _rec(self._tname + ".fw_read", "fast_weight", flops=rd,
             state_bytes=_nb(len(segs) * B * f * f, c.state_bits),
             shape=f"T{T} pending{P} segs{len(segs)} f{f}")
        _rec(self._tname + ".fw_update", "fast_weight", flops=up,
             state_bytes=_nb(2 * n_commit * B * f * f + 2 * B * (P + rem) * f, c.state_bits),
             shape=f"commits{n_commit} chunk{C}")
        if track and n_commit:                                      # pre-verify state must survive a commit
            _rec(self._tname + ".fw_checkpoint", "fast_weight",
                 state_bytes=_nb(2 * B * f * f, c.state_bits), shape="copy S for rollback")

    def _fast_weights(self, x, st, write: bool, track: bool = False):
        c = self.cfg
        B, T, _ = x.shape
        f, C = c.fw_dim, c.fw_chunk
        q = self.fw_q(x).float()
        k = F.normalize(self.fw_k(x).float(), dim=-1)
        v = self.fw_v(x).float()
        b = torch.sigmoid(self.fw_b(x).float())
        if "S" not in st:
            st.update(S=x.new_zeros(B, f, f, dtype=torch.float32), pk=k[:, :0], pu=v[:, :0])
        P = st["pk"].shape[1]
        n_tot = P + T
        n_commit = n_tot // C if write else 0
        if _tracing():
            self._fw_account(B, P, T, n_commit, track)
        if x.is_meta:
            o = x.new_empty(B, T, f)
            if write:
                rem = n_tot % C
                if track:
                    st["_undo"] = dict(S0=st["S"], K=x.new_empty(B, n_tot, f, dtype=torch.float32),
                                       U=x.new_empty(B, n_tot, f, dtype=torch.float32), P=P)
                st["pk"] = x.new_empty(B, rem, f, dtype=torch.float32)
                st["pu"] = x.new_empty(B, rem, f, dtype=torch.float32)
            return o.to(x.dtype)
        S0 = S = st["S"]
        pk, pu = st["pk"], st["pu"]
        K = torch.cat([pk, k], 1)
        outs, Us = [], [pu]
        for ci in range(math.ceil(n_tot / C)):
            lo, hi = ci * C, min((ci + 1) * C, n_tot)
            a = max(lo, P)                                          # first new token in this chunk
            Kp, Up = K[:, lo:a], pu[:, lo:a]                        # pending rows (first chunk only)
            Kn = K[:, a:hi]
            Vn, bn, Qn = v[:, a - P:hi - P], b[:, a - P:hi - P], q[:, a - P:hi - P]
            St = S.transpose(1, 2)
            rhs = bn * (Vn - Kn @ St - (Kn @ Kp.transpose(1, 2)) @ Up)
            A = torch.tril(bn * (Kn @ Kn.transpose(1, 2)), -1)
            eye = torch.eye(hi - a, dtype=A.dtype, device=A.device).expand_as(A)
            Un = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
            outs.append(Qn @ St + (Qn @ Kp.transpose(1, 2)) @ Up + torch.tril(Qn @ Kn.transpose(1, 2)) @ Un)
            Us.append(Un)
            if write and hi - lo == C:
                S = S + torch.cat([Up, Un], 1).transpose(1, 2) @ K[:, lo:hi]
        o = torch.cat(outs, 1)
        if write:
            U = torch.cat(Us, 1)
            n_full = (n_tot // C) * C
            st.update(S=S, pk=K[:, n_full:], pu=U[:, n_full:])
            if track:
                st["_undo"] = dict(S0=S0, K=K, U=U, P=P)
        return o.to(x.dtype)

    def forward(self, x, ctx: StepCtx, write: bool = True):
        c = self.cfg
        T = x.shape[1]
        m = self._lookup(ctx.ids_ctx, T)
        kx, vx = self.wk(m), self.wv(m)
        g = torch.sigmoid((self.gate_nx(x) * self.gate_nk(kx)).sum(-1, keepdim=True) / math.sqrt(c.d_model))
        out = g * vx
        st = ctx.cache.fw.setdefault(self.idx, {})
        out = out + self.fw_o(self._fast_weights(x, st, write, ctx.cache.track))
        return out


# =============================================================================================
# Multi-stream gated residual (mHC-style)
# =============================================================================================
class StreamMix(nn.Module):
    """X [B,T,n,d]:  x_in = sum_i a_i X_i ;  y = f(x_in) ;  X' = H X + b ⊗ y,
    a = sigmoid(.), b = 2 sigmoid(.), H = Sinkhorn(exp(.)) doubly stochastic; all input-dependent."""

    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        n, d = cfg.n_streams, cfg.d_model
        self.cfg, self.n = cfg, n
        self.norm = RMSNorm(cfg, n * d)
        self.proj = Linear(cfg, n * d, 2 * n + n * n)
        nn.init.zeros_(self.proj.weight)
        self.pre_b = nn.Parameter(torch.zeros(n))
        self.post_b = nn.Parameter(torch.zeros(n))
        self.res_b = nn.Parameter(torch.eye(n) * 4.0)

    def forward(self, X, fn: Callable):
        c, n = self.cfg, self.n
        B, T, _, d = X.shape
        dyn = self.proj(self.norm(X.reshape(B, T, n * d))).float()
        a = torch.sigmoid(self.pre_b + dyn[..., :n])
        b = 2 * torch.sigmoid(self.post_b + dyn[..., n:2 * n])
        Hm = torch.exp(self.res_b + dyn[..., 2 * n:].view(B, T, n, n))
        for _ in range(c.sinkhorn_iters):
            Hm = Hm / Hm.sum(-1, keepdim=True)
            Hm = Hm / Hm.sum(-2, keepdim=True)
        x_in = torch.einsum("btn,btnd->btd", a.to(X.dtype), X)
        y = fn(x_in)
        Xn = torch.einsum("btij,btjd->btid", Hm.to(X.dtype), X) + b.to(X.dtype)[..., None] * y[:, :, None, :]
        if _tracing():
            _rec(self._tname, "residual_mix", flops=2.0 * B * T * (n * n * d + 2 * n * d),
                 act_bytes=_nb(3 * B * T * n * d, c.act_bits))
        return Xn


# =============================================================================================
# Decoder layer & trunk
# =============================================================================================
class DecoderLayer(nn.Module):
    def __init__(self, cfg: Omni100TConfig, idx: int):
        super().__init__()
        self.cfg, self.idx = cfg, idx
        self.is_writer = cfg.kv_writer(idx) == idx
        self.attn_mix = StreamMix(cfg)
        self.attn_norm = RMSNorm(cfg, cfg.d_model)
        self.ple_proj = Linear(cfg, cfg.ple_dim, cfg.d_model)
        self.attn = GlobalAttention(cfg, idx) if cfg.is_global(idx) else SWAttention(cfg, idx)
        if cfg.is_mem(idx):
            self.mem_mix = StreamMix(cfg)
            self.mem_norm = RMSNorm(cfg, cfg.d_model)
            self.mem = MemoryLayer(cfg, idx)
        else:
            self.mem = None
        self.ffn_mix = StreamMix(cfg)
        self.ffn_norm = RMSNorm(cfg, cfg.d_model)
        self.ffn = MoE(cfg) if cfg.is_moe(idx) else SwiGLU(cfg, cfg.d_model, cfg.dense_ff)

    def forward(self, X, ctx: StepCtx, first_pass: bool, run_moe: bool = True):
        """First pass writes KV/memory. Later core passes optionally skip MoE only."""
        ple = ctx.ple[:, :, self.idx]
        X = self.attn_mix(X, lambda x: self.attn(self.attn_norm(x + self.ple_proj(ple)), ctx,
                                                  first_pass and self.is_writer))
        if self.mem is not None and first_pass:
            X = self.mem_mix(X, lambda x: self.mem(self.mem_norm(x), ctx, True))
        if run_moe or not self.cfg.is_moe(self.idx):
            X = self.ffn_mix(X, lambda x: self.ffn(self.ffn_norm(x)))
        return X


class EncBlock(nn.Module):
    """Pre-norm transformer block for encoders / drafter / MTP (no KV cache)."""

    def __init__(self, cfg, d, heads, ff, causal=False):
        super().__init__()
        self.cfg, self.h, self.causal = cfg, heads, causal
        self.n1, self.n2 = RMSNorm(cfg, d), RMSNorm(cfg, d)
        self.qkv, self.o = Linear(cfg, d, 3 * d), Linear(cfg, d, d)
        self.fc1, self.fc2 = Linear(cfg, d, ff), Linear(cfg, ff, d)

    def forward(self, x):
        B, T, d = x.shape
        H, hd = self.h, d // self.h
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        if _tracing():
            eff = T * (T + 1) / 2 if self.causal else T * T
            _rec(self._tname + ".core", "attn", flops=2.0 * B * H * eff * 2 * hd,
                 act_bytes=_nb(4 * B * T * d, self.cfg.act_bits), shape=f"B{B} H{H} T{T}")
        o = x.new_empty(B, H, T, hd) if x.is_meta else F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.o(o.transpose(1, 2).reshape(B, T, d))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class MultimodalEncoders(nn.Module):
    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        if cfg.use_vision:
            self.v_patch = Linear(cfg, 3 * cfg.patch ** 2, cfg.vision_d)
            self.v_pos = nn.Parameter(torch.zeros((cfg.img_size // cfg.patch) ** 2, cfg.vision_d))
            self.v_blocks = nn.ModuleList([EncBlock(cfg, cfg.vision_d, cfg.vision_heads, cfg.vision_ff)
                                           for _ in range(cfg.vision_layers)])
            self.v_merge1 = Linear(cfg, cfg.merge ** 2 * cfg.vision_d, d)
            self.v_merge2 = Linear(cfg, d, d)
        if cfg.use_audio:
            self.a_in = Linear(cfg, cfg.n_mels * cfg.audio_stride, cfg.audio_d)
            self.a_blocks = nn.ModuleList([EncBlock(cfg, cfg.audio_d, cfg.audio_heads, cfg.audio_ff)
                                           for _ in range(cfg.audio_layers)])
            self.a_out = Linear(cfg, cfg.audio_d, d)
        if cfg.use_action:
            self.act1 = Linear(cfg, cfg.action_patch_dim, cfg.action_hidden)
            self.act2 = Linear(cfg, cfg.action_hidden, d)

    def vision(self, px):                          # [N,3,S,S] -> [N, tokens, d]
        c = self.cfg
        N, _, S, _ = px.shape
        p, g = c.patch, S // c.patch
        x = px.view(N, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(N, g * g, 3 * p * p)
        x = self.v_patch(x) + self.v_pos
        for blk in self.v_blocks:
            x = blk(x)
        m = c.merge
        x = x.view(N, g // m, m, g // m, m, -1).permute(0, 1, 3, 2, 4, 5).reshape(N, (g // m) ** 2, -1)
        return self.v_merge2(F.gelu(self.v_merge1(x)))

    def audio(self, mel):                          # [B, n_mels, F] -> [B, F/stride, d]
        c = self.cfg
        B, M, Fr = mel.shape
        s = c.audio_stride
        x = mel[..., :Fr // s * s].transpose(1, 2).reshape(B, Fr // s, M * s)
        x = self.a_in(x)
        for blk in self.a_blocks:
            x = blk(x)
        return self.a_out(x)

    def action(self, st):                          # [N, tokens, patch_dim] -> [N, tokens, d]
        return self.act2(F.gelu(self.act1(st)))


class Omni100TModel(nn.Module):
    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = Embed(cfg, cfg.vocab_size, d)
        self.ple = Embed(cfg, cfg.vocab_size, cfg.n_layers * cfg.ple_dim)
        self.encoders = MultimodalEncoders(cfg)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.n_layers)])
        self.loop_inject = Linear(cfg, d, d)
        self.halt = Linear(cfg, d, 1)
        self.latent_in = Linear(cfg, d, d)       # latent thinking: hidden -> next input embedding
        self.final_mix = nn.Parameter(torch.zeros(cfg.n_streams))
        self.norm = RMSNorm(cfg, d)

    def _core(self, X, ctx: StepCtx, first_pass: bool):
        c = self.cfg
        n = c.core_end - c.core_start
        for i in range(c.core_start, c.core_end):
            # Deterministic evenly spaced repeated-MoE layers. All physical layers
            # run their MoE on pass 1. The ratio only controls later passes.
            run_moe = first_pass or (int((i - c.core_start + 1) * c.repeat_core_moe_ratio)
                                     > int((i - c.core_start) * c.repeat_core_moe_ratio))
            X = self.layers[i](X, ctx, first_pass, run_moe=run_moe)
        return X

    # -------- multimodal input assembly (batch 1) --------
    def embed_multimodal(self, segments: List[Tuple[str, torch.Tensor]]):
        """segments: [("text", ids[T]), ("image"/"video", px[N,3,S,S]), ("audio", mel[n_mels,F]),
                      ("action", states[N,tok,patch_dim])] -> (embeds [1,T,d], token_ids [1,T])"""
        embs, ids = [], []
        for kind, t in segments:
            if kind == "text":
                e = self.embed(t[None])
                i = t[None]
            elif kind in ("image", "video"):
                e = self.encoders.vision(t).reshape(1, -1, self.cfg.d_model)
                i = None
            elif kind == "audio":
                e = self.encoders.audio(t[None])
                i = None
            elif kind == "action":
                e = self.encoders.action(t).reshape(1, -1, self.cfg.d_model)
                i = None
            else:
                raise ValueError(kind)
            embs.append(e)
            ids.append(i if i is not None else torch.full(e.shape[:2], -1, dtype=torch.long, device=e.device))
        return torch.cat(embs, 1), torch.cat(ids, 1)

    def forward(self, input_ids=None, inputs_embeds=None, token_ids=None,
                cache: Optional[Cache] = None, n_loops: Optional[int] = None):
        c = self.cfg
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
            token_ids = input_ids
        B, T, d = inputs_embeds.shape
        dev = inputs_embeds.device
        if token_ids is None:
            token_ids = torch.full((B, T), -1, dtype=torch.long, device=dev)
        cache = cache if cache is not None else Cache()
        pos = torch.arange(cache.len, cache.len + T, device=dev)
        tail = cache.ids_tail if cache.ids_tail is not None else \
            torch.full((B, c.max_order - 1), -1, dtype=torch.long, device=dev)
        ids_ctx = torch.cat([tail, token_ids], 1)
        has_id = (token_ids >= 0)
        ple = self.ple(token_ids.clamp(min=0)).view(B, T, c.n_layers, c.ple_dim)
        ple = ple * has_id[..., None, None].to(ple.dtype)
        ctx = StepCtx(pos, cache, ids_ctx, ple)
        if cache.track:
            cache._undo["ids_ctx"] = ids_ctx

        X = inputs_embeds[:, :, None, :].expand(B, T, c.n_streams, d).contiguous()
        for i in range(0, c.core_start):
            X = self.layers[i](X, ctx, True)

        if c.core_end > c.core_start:
            e = self.loop_inject(X.mean(2))
            if X.is_meta and n_loops is None:
                # Workload accounting: halting is data-dependent, so charge the expectation.
                # Pass 1 (writes KV / memory) is exact; passes 2.. are identical in cost, so one
                # later pass is traced with every record multiplied by (expected_loops - 1).
                el = min(max(float(c.expected_loops), 1.0), float(c.max_loops))
                X = self._core(X, ctx, True)
                if el > 1.0:
                    with _trace_scale(el - 1.0):
                        self.halt(X.mean(2))
                        X = self._core(X + e[:, :, None, :], ctx, False)
            else:
                n_loops = n_loops or c.max_loops
                still = torch.ones(B, T, dtype=torch.bool, device=dev)
                for l in range(n_loops):
                    Xi = self._core(X if l == 0 else X + e[:, :, None, :], ctx, l == 0)
                    X = Xi if l == 0 else torch.where(still[..., None, None], Xi, X)
                    if l < n_loops - 1:
                        p = torch.sigmoid(self.halt(X.mean(2)).squeeze(-1).float())
                        if not X.is_meta:
                            still = still & (p < c.halt_threshold)
                            if not bool(still.any()):
                                break

        for i in range(c.core_end, c.n_layers):
            X = self.layers[i](X, ctx, True)

        h = self.norm(torch.einsum("n,btnd->btd", torch.softmax(self.final_mix, 0).to(X.dtype), X))
        cache.ids_tail = ids_ctx[:, -(c.max_order - 1):]
        cache.end_step(c, T)
        return h, cache


# =============================================================================================
# Output heads
# =============================================================================================
class MTPModule(nn.Module):
    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        d = cfg.d_model
        self.nh, self.ne = RMSNorm(cfg, d), RMSNorm(cfg, d)
        self.proj = Linear(cfg, 2 * d, d)
        self.block = EncBlock(cfg, d, cfg.n_heads, cfg.dense_ff, causal=True)

    def forward(self, h, e):
        return self.block(self.proj(torch.cat([self.nh(h), self.ne(e)], -1)))


class BlockDiffusionDrafter(nn.Module):
    """Drafts a block of L tokens in `steps` parallel denoising passes, conditioned on the last
    `draft_ctx` trunk hidden states. The trunk then verifies the block autoregressively."""

    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        self.cfg = cfg
        dd = cfg.draft_d
        self.ctx_proj = Linear(cfg, cfg.d_model, dd)
        self.tok_emb = Embed(cfg, cfg.vocab_size, dd)
        self.mask_emb = nn.Parameter(torch.zeros(dd))
        self.blocks = nn.ModuleList([EncBlock(cfg, dd, cfg.draft_heads, cfg.draft_ff) for _ in range(cfg.draft_layers)])
        self.norm = RMSNorm(cfg, dd)
        self.head = Linear(cfg, dd, cfg.vocab_size) if cfg.draft_own_head else Linear(cfg, dd, cfg.d_model)

    def forward(self, ctx_hidden, L: int, steps: int, lm_head: nn.Module):
        B = ctx_hidden.shape[0]
        cx = self.ctx_proj(ctx_hidden)
        toks = torch.full((B, L), -1, dtype=torch.long, device=cx.device)
        for s in range(steps):
            e = torch.where((toks >= 0)[..., None], self.tok_emb(toks.clamp(min=0)), self.mask_emb.to(cx.dtype))
            h = torch.cat([cx, e], 1)
            for blk in self.blocks:
                h = blk(h)
            h = self.head(self.norm(h[:, -L:]))
            logits = h if self.cfg.draft_own_head else lm_head(h)
            conf, pred = logits.float().softmax(-1).max(-1)
            n_rev = math.ceil(L * (s + 1) / steps)
            conf = conf.masked_fill(toks >= 0, float("inf"))
            keep = torch.zeros_like(toks, dtype=torch.bool).scatter_(-1, conf.topk(n_rev, -1).indices, True)
            toks = torch.where(keep, torch.where(toks >= 0, toks, pred), torch.full_like(toks, -1))
        return toks


class Omni100TForCausalLM(nn.Module):
    def __init__(self, cfg: Omni100TConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Omni100TModel(cfg)
        self.lm_head = Linear(cfg, cfg.d_model, cfg.vocab_size)
        self.mtp = nn.ModuleList([MTPModule(cfg) for _ in range(cfg.mtp_depth)])
        self.drafter = BlockDiffusionDrafter(cfg)
        annotate(self)

    def forward(self, input_ids=None, inputs_embeds=None, token_ids=None, cache=None,
                n_loops=None, labels=None, logits_to_keep: int = 0):
        h, cache = self.model(input_ids, inputs_embeds, token_ids, cache, n_loops)
        logits = self.lm_head(h if logits_to_keep == 0 else h[:, -logits_to_keep:])
        loss = None
        if labels is not None:
            T = h.shape[1]
            loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten())
            hk = h
            for k, mtp in enumerate(self.mtp, start=1):
                if T - k - 1 <= 0:
                    break
                e = self.model.embed(input_ids[:, k:])
                hk = mtp(hk[:, :T - k], e)
                lk = self.lm_head(hk[:, :-1])
                loss = loss + self.cfg.mtp_loss_weight * F.cross_entropy(
                    lk.flatten(0, 1).float(), labels[:, k + 1:].flatten())
        return {"logits": logits, "loss": loss, "hidden": h, "cache": cache}

    # -------- inference building blocks (used by workload.py) --------
    @torch.no_grad()
    def latent_step(self, h_last, cache: Cache, n_loops=None):
        """One latent thinking step: feed the last hidden state back as the next input."""
        return self.model(inputs_embeds=self.model.latent_in(h_last), cache=cache, n_loops=n_loops)[0]

    @torch.no_grad()
    def draft(self, ctx_hidden, L=None, steps=None):
        c = self.cfg
        return self.drafter(ctx_hidden, L or c.draft_len, steps or c.draft_steps, self.lm_head)

    @torch.no_grad()
    def verify(self, block_ids, cache: Cache, n_loops=None):
        """Score a drafted block (plus the anchor token) with the trunk in one pass."""
        return self.forward(block_ids, cache=cache, n_loops=n_loops)["logits"]


# =============================================================================================
# Parameter accounting
# =============================================================================================
def param_breakdown(model: nn.Module) -> Dict[str, float]:
    groups: Dict[str, float] = {}
    for n, p in model.named_parameters():
        if ".table" in n: g = "cond_memory_tables"
        elif ".mem." in n: g = "cond_memory_proj"
        elif "w_gate" in n or "w_up" in n or "w_down" in n: g = "moe_routed_experts"
        elif ".shared" in n: g = "moe_shared_experts"
        elif ".router" in n or "route_bias" in n: g = "moe_router"
        elif ".ffn." in n: g = "dense_ffn"
        elif ".attn." in n: g = "attention"
        elif "mix" in n: g = "residual_mix"
        elif "encoders" in n: g = "encoders"
        elif n.startswith("drafter"): g = "drafter"
        elif n.startswith("mtp"): g = "mtp"
        elif "lm_head" in n: g = "lm_head"
        elif "model.embed" in n or "model.ple" in n or "ple_proj" in n: g = "embedding_ple"
        else: g = "other"
        groups[g] = groups.get(g, 0.0) + p.numel()
    groups["TOTAL"] = sum(v for k, v in groups.items())
    return groups


def expert_gemm_flops_report(tracer: Tracer, phase: str) -> Dict[str, float]:
    """Separate routed MoE expert GEMMs from shared-expert GEMMs and all model FLOPs.

    Expert FLOPs proportions are descriptive, not fixed targets. Both routed
    and shared expert GEMMs are included in `all_expert_fraction`.
    """
    records = [r for r in tracer.records if r["phase"] == phase]
    total = sum(r["flops"] for r in records)
    routed = sum(r["flops"] for r in records if r["op"] == "moe_experts")
    shared = sum(r["flops"] for r in records if ".shared." in r["name"] and r["op"] == "gemm")
    return {
        "total_flops": total,
        "routed_expert_flops": routed,
        "shared_expert_flops": shared,
        "routed_fraction": routed / total if total else 0.0,
        "all_expert_fraction": (routed + shared) / total if total else 0.0,
    }


def kv_bytes_per_token(cfg: Omni100TConfig) -> Dict[str, float]:
    """Persistent per-token KV (global layers; SWA is bounded by the window)."""
    g_writers = [i for i in range(cfg.n_layers) if cfg.is_global(i) and cfg.kv_writer(i) == i]
    s_writers = [i for i in range(cfg.n_layers) if not cfg.is_global(i) and cfg.kv_writer(i) == i]
    Dk = cfg.kv_latent_dim + cfg.rope_dim
    glob = len(g_writers) * _nb(Dk, cfg.kv_bits)
    blocks = len(g_writers) * _nb(Dk, cfg.kv_bits) / cfg.compress_block
    swa_tok = len(s_writers) * _nb(2 * cfg.swa_kv_heads * cfg.head_dim, cfg.kv_bits)
    return dict(global_writers=len(g_writers), swa_writers=len(s_writers),
                global_bytes_per_token=glob, block_summary_bytes_per_token=blocks,
                total_growing_bytes_per_token=glob + blocks,
                swa_bytes_per_token_in_window=swa_tok,
                swa_bytes_per_sequence=swa_tok * cfg.swa_window,
                fast_weight_bytes_per_sequence=sum(cfg.is_mem(i) for i in range(cfg.n_layers))
                * _nb(cfg.fw_dim ** 2, cfg.state_bits))


# =============================================================================================
# Self-test (tiny config): full-sequence forward == incremental decoding
# =============================================================================================
def _selftest():
    torch.manual_seed(0)
    cfg = Omni100TConfig.tiny()
    m = Omni100TForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():                 # make routing/halting non-trivial
            if p.dim() >= 2:
                p.normal_(0, 0.05)
    T, P = 40, 13                                # T > dense_ctx_limit exercises the long path
    ids = torch.randint(0, cfg.vocab_size, (2, T))
    with torch.no_grad():
        full = m(ids, n_loops=3)["logits"]
        cache = Cache()
        parts = [m(ids[:, :P], cache=cache, n_loops=3)["logits"]]
        t = P
        while t < T:
            s = min(3, T - t)
            parts.append(m(ids[:, t:t + s], cache=cache, n_loops=3)["logits"])
            t += s
        inc = torch.cat(parts, 1)
    err = (full - inc).abs().max().item()
    print(f"[tiny] full vs incremental max|diff| = {err:.2e}")
    assert err < 1e-4, err

    # speculative verify + partial rollback == plain decoding of the accepted tokens.
    # P0=21, block of 6 -> crosses a fast-weight chunk (24), a compression block (24) and the
    # dense limit (24); keep=0/2 must undo a committed chunk, keep=4 must re-commit it.
    P0, Tb = 21, 6
    with torch.no_grad():
        for keep in (0, 2, 4, 6):
            cache = Cache()
            parts = [m(ids[:, :P0], cache=cache, n_loops=3)["logits"]]
            block = ids[:, P0:P0 + Tb].clone()
            block[:, keep:] = (block[:, keep:] + 7) % cfg.vocab_size        # rejected drafts
            cache.snapshot()
            parts.append(m.verify(block, cache, n_loops=3)[:, :keep])
            cache.rollback(cfg, keep)
            t = P0 + keep
            while t < T:
                s = min(3, T - t)
                parts.append(m(ids[:, t:t + s], cache=cache, n_loops=3)["logits"])
                t += s
            err = (full - torch.cat(parts, 1)).abs().max().item()
            print(f"[tiny] verify+rollback keep={keep}: max|diff| = {err:.2e}")
            assert err < 1e-4, (keep, err)

    # meta accounting: expected_loops=2 must equal an explicit 2-pass trace
    with torch.device("meta"):
        mm = Omni100TForCausalLM(cfg)
    tot = {}
    for tag, nl in (("expected", None), ("explicit", 2)):
        tr = Tracer(cfg)
        with tr.run("prefill"), torch.no_grad():
            mm(torch.zeros(1, 32, dtype=torch.long, device="meta"), n_loops=nl)
        tot[tag] = tr.totals()["flops"]
    print(f"[tiny/meta] expected_loops=2 flops={tot['expected']:.4e}, explicit n_loops=2 flops={tot['explicit']:.4e}")
    assert abs(tot["expected"] - tot["explicit"]) <= 1e-9 * tot["explicit"]

    # training step with MTP + multimodal + drafter smoke tests
    out = m(ids, labels=ids, n_loops=2)
    out["loss"].backward()
    print(f"[tiny] train loss = {out['loss'].item():.3f} (backward ok)")
    with torch.no_grad():
        segs = [("text", ids[0, :5]), ("image", torch.randn(2, 3, cfg.img_size, cfg.img_size)),
                ("audio", torch.randn(cfg.n_mels, 40)), ("action", torch.randn(2, cfg.action_tokens, cfg.action_patch_dim))]
        emb, tid = m.model.embed_multimodal(segs)
        h, cache = m.model(inputs_embeds=emb, token_ids=tid)
        h2 = m.latent_step(h[:, -1:], cache)
        blk = m.draft(h[:, -cfg.draft_ctx:])
        lg = m.verify(torch.cat([ids[:1, :1], blk], 1), cache)
    print(f"[tiny] multimodal tokens={emb.shape[1]}, draft block={tuple(blk.shape)}, verify logits={tuple(lg.shape)}")

    # trace on the tiny config (real tensors) to sanity check accounting
    tr = Tracer(cfg)
    with tr.run("prefill"), torch.no_grad():
        m(ids[:1], n_loops=2)
    print(f"[tiny] traced records={len(tr.records)}, total GFLOP={tr.totals()['flops'] / 1e9:.4f}")


def _meta_report(batch: int = 64, ctx: int = 131072, prefill: int = 8192, block: int = 16):
    """Reference 20T config on meta: params, per-sequence state, and per-phase workload."""
    cfg = Omni100TConfig.reference_20t()
    cfg.validate_reference()
    with torch.device("meta"):
        m = Omni100TForCausalLM(cfg)
    pb = param_breakdown(m)
    print(f"[20T] routed top-k={cfg.k_min}-{cfg.k_max} (mean {cfg.k_avg:g}) + "
          f"{cfg.n_shared_experts} shared = total {cfg.k_min + cfg.n_shared_experts}-"
          f"{cfg.k_max + cfg.n_shared_experts} (mean {cfg.k_avg + cfg.n_shared_experts:g}); "
          f"channels={cfg.expert_channel_utilization:.0%}, "
          f"later-core-MoE={cfg.repeat_core_moe_ratio:.0%}")
    print(f"[20T] {cfg.n_layers} layers | {cfg.n_experts} experts/MoE | "
          f"{cfg.routed_expert_params / 1e6:.2f}M/expert | {cfg.routed_expert_count:,} routed experts")
    print(f"[20T] params total {pb['TOTAL'] / 1e12:.2f}T | routed experts {pb['moe_routed_experts'] / 1e12:.2f}T"
          f" | memory tables {pb['cond_memory_tables'] / 1e12:.2f}T")
    kv = kv_bytes_per_token(cfg)
    print(f"[20T] global KV {kv['total_growing_bytes_per_token'] / 1e3:.1f} KB/token | SWA "
          f"{kv['swa_bytes_per_sequence'] / 2**20:.0f} MiB/seq | fast weights "
          f"{kv['fast_weight_bytes_per_sequence'] / 2**20:.0f} MiB/seq")
    dev = dict(device="meta", dtype=torch.long)
    with torch.no_grad():
        tr = Tracer(cfg)
        with tr.run("prefill"):
            m(torch.zeros(1, prefill, **dev), logits_to_keep=1)
        cache = Cache.fake(cfg, batch, ctx)
        with tr.run("decode"):
            m(torch.zeros(batch, 1, **dev), cache=cache)
        cache = Cache.fake(cfg, batch, ctx)
        with tr.run("verify"):
            cache.snapshot()
            m(torch.zeros(batch, block + 1, **dev), cache=cache)
            cache.rollback(cfg, block // 2)
    for ph, n_tok in (("prefill", prefill), ("decode", batch), ("verify", batch * (block + 1))):
        t = tr.totals(ph)
        ef = expert_gemm_flops_report(tr, ph)
        print(f"[20T] {ph:7s}: routed expert GEMM={ef['routed_fraction']:.1%}, "
              f"routed+shared expert GEMM={ef['all_expert_fraction']:.1%}")
        print(f"[20T] {ph:7s} ({n_tok} tok): {t['flops'] / n_tok / 1e12:6.2f} TFLOP/tok | HBM "
              f"{t['hbm_bytes'] / n_tok / 1e9:8.2f} GB/tok | pool {t['pool_bytes'] / n_tok / 1e3:6.0f} KB/tok | "
              f"a2a {t['a2a_bytes'] / n_tok / 1e6:6.1f} MB/tok | intensity {t['intensity']:7.1f}")
    return tr


# Public 20T names (original implementation class names kept for compatibility).
Omni20TConfig = Omni100TConfig
Omni20TModel = Omni100TModel
Omni20TForCausalLM = Omni100TForCausalLM


if __name__ == "__main__":
    import sys
    _selftest()
    if "--meta" in sys.argv:
        _meta_report()
