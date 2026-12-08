"""Standalone global-causal-GQA VLA; ordinary residual, no Engram/mHC.
All ViT patches are individually projected to VLM width. No pixel-unshuffle,
spatial merge or 1/9 token reduction. Image delimiters/newlines are retained.
Large parameter counts use meta only; numerical tests use tiny widths with
full requested image sizes/sequences and ten Euler steps. See README.md.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict,dataclass,replace
import hashlib,json,math,time
from pathlib import Path
import torch
from torch import Tensor,nn
import torch.nn.functional as F
__version__="4.0.0-mot-gqa-full-patches"
CHECKPOINT_VERSION="mot-gqa-full-patches-4.0.0"
ARCHITECTURE="mot-causal-gqa-ordinary-residual-full-patches"
SOURCE_REVISION="314113f8a7dadb388215396ba5fbee2c610a04d6"





@dataclass(frozen=True)
class Config:
    name: str = "student300b"
    vocab_size: int = 129280
    width: int = 5120
    layers: int = 40
    heads: int = 64
    kv_heads: int = 8
    rope_thetas: tuple[float, ...] = (10000., 10000.) + (160000.,) * 38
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
    eps: float = 1e-6  # fp32 reference stabilization; teacher uses 1e-20.
    vision_width: int = 1024
    vision_layers: int = 32
    vision_heads: int = 16
    vision_mlp: int = 2816
    patch_size: int = 14
    image_size: int = 546  # 39x39 patch tokens, no spatial token merge.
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
    def image_tokens(self):
        grid = self.image_size // self.patch_size
        # start + each row's features and newline + end
        return grid * grid + grid + 2

    def validate(self):
        if self.heads % self.kv_heads or self.heads % self.o_groups:
            raise ValueError("Query heads must divide into KV groups and output groups")
        if len(self.rope_thetas) != self.layers or self.rope_dim % 2 or self.rope_dim > self.head_dim:
            raise ValueError("Invalid RoPE schedule/dimension")
        if self.vision_width % self.vision_heads or (self.vision_width // self.vision_heads) % 4:
            raise ValueError("Invalid 2D-RoPE vision head dimension")
        if not 0 < self.action_layers <= len(self.rope_thetas) or self.action_width % 2 or self.topk > self.experts:
            raise ValueError("Invalid action layer count or expert routing")
        if self.image_size % self.patch_size or self.horizon != 50 or self.query_chunk < 1:
            raise ValueError("Invalid image/horizon/query chunk")

def get_config(name: str) -> Config:
    base = Config()
    tiny = replace(base, name="tiny", vocab_size=512, width=64, layers=8,
                   heads=4, kv_heads=2, head_dim=16, rope_dim=4, q_rank=16, o_rank=16, o_groups=2,
                   rope_thetas=(10000.,) + (160000.,) * 6 + (10000.,),
                   experts=4, topk=2, expert_dim=32,
                   vision_width=32, vision_layers=2, vision_heads=4, vision_mlp=64,
                   image_size=84, action_width=32, action_layers=8,
                   action_q_rank=8, action_o_rank=8, action_mlp=64)
    configs={"tiny":tiny,
             "tiny_teacher":replace(tiny,name="tiny_teacher",width=96,heads=6,
                                    experts=8,expert_dim=64,q_rank=24,vision_width=48,
                                    vision_heads=6,action_width=48,action_q_rank=12),
             "student30b":replace(base,name="student30b",experts=24,expert_dim=1408),
             "student300b":base}
    if name not in configs: raise ValueError(f"Unknown config {name!r}")
    c=configs[name];c.validate();return c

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
        self.align1 = nn.Linear(c.vision_width, c.width)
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
        # Project each ViT patch independently; retain every spatial position.
        x = self.align2(F.gelu(self.align1(self.norm(x)))).view(b * views, gh, gw, -1)
        out_h, out_w = gh, gw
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


def grouped_attention(q, k, v, allowed, sink, query_chunk):
    """Exact causal/masked GQA. No KV repeat, window, compressor or retrieval.

    q [B,Q,H,D], k/v [B,K,Hkv,D], allowed [B,Q,K]. Query chunking
    controls intermediate memory, and NEVER removes any allowed key position.
    The original learned per-head sink is retained (implicit zero value).
    """
    b,n,h,d=q.shape
    kh=k.shape[2];groups=h//kh
    if h % kh or k.shape != v.shape: raise ValueError("Invalid GQA geometry")
    result=[]
    for start in range(0,n,query_chunk):
        end=min(n,start+query_chunk)
        qq=q[:,start:end].float().reshape(b,end-start,kh,groups,d)
        score=torch.einsum("bqhgd,bkhd->bqhgk",qq,k.float()) / math.sqrt(d)
        score=score.masked_fill(~allowed[:,start:end,None,None,:],-torch.inf)
        extra=sink.float().view(1,1,kh,groups,1).expand(b,end-start,-1,-1,-1)
        prob=torch.cat((score,extra),-1).softmax(-1)[...,:-1]
        y=torch.einsum("bqhgk,bkhd->bqhgd",prob,v.float())
        result.append(y.reshape(b,end-start,h,d).to(q.dtype))
    return torch.cat(result,1)

class GlobalGQAAttention(nn.Module):
    """Per-layer global CAUSAL GQA, low-rank Q/O sizes preserved."""
    def __init__(self,c,layer):
        super().__init__();self.c=c;self.theta=c.rope_thetas[layer]
        self.qa=nn.Linear(c.width,c.q_rank,bias=False);self.qnorm=RMSNorm(c.q_rank,c.eps)
        self.qb=nn.Linear(c.q_rank,c.heads*c.head_dim,bias=False)
        self.k=nn.Linear(c.width,c.kv_heads*c.head_dim,bias=False)
        self.v=nn.Linear(c.width,c.kv_heads*c.head_dim,bias=False)
        self.knorm,self.vnorm=RMSNorm(c.head_dim,c.eps),RMSNorm(c.head_dim,c.eps)
        self.oa=nn.Parameter(torch.randn(c.o_groups,c.o_rank,c.heads*c.head_dim//c.o_groups)*(c.head_dim*c.heads//c.o_groups)**-0.5)
        self.ob=nn.Linear(c.o_groups*c.o_rank,c.width,bias=False)
        self.sink=nn.Parameter(torch.zeros(c.heads))

    def project(self,x):
        c=self.c;b,n,_=x.shape;pos=torch.arange(n,device=x.device)
        q=rotary(self.qb(self.qnorm(self.qa(x))).view(b,n,c.heads,c.head_dim),pos,c.rope_dim,self.theta)
        k=rotary(self.knorm(self.k(x).view(b,n,c.kv_heads,c.head_dim)),pos,c.rope_dim,self.theta)
        v=self.vnorm(self.v(x).view(b,n,c.kv_heads,c.head_dim))
        return q,k,v

    def forward(self,x,valid,capture_kv=False):
        c=self.c;q,k,v=self.project(x);n=x.shape[1];pos=torch.arange(n,device=x.device)
        allowed=(pos[None,:]<=pos[:,None])[None] & valid[:,None,:]
        y=grouped_attention(q,k,v,allowed,self.sink,c.query_chunk)
        # Standard RoPE rotates Q/K, NOT V: no inverse-RoPE on the output.
        y=y.reshape(x.shape[0],n,c.o_groups,-1)
        result=self.ob(torch.einsum("blgd,grd->blgr",y,self.oa.to(x.dtype)).flatten(2))*valid[...,None]
        return (result,(k,v)) if capture_kv else result

class Block(nn.Module):
    """Single-stream pre-norm Transformer with ordinary additive residuals."""
    def __init__(self,c,layer):
        super().__init__()
        self.attention,self.ffn=GlobalGQAAttention(c,layer),MoE(c)
        self.n1,self.n2=RMSNorm(c.width,c.eps),RMSNorm(c.width,c.eps)

    def forward(self,h,valid,image_mask,capture_kv=False):
        result=self.attention(self.n1(h),valid,capture_kv)
        y,kv=result if capture_kv else (result,None)
        h=h+y
        h=h+self.ffn(self.n2(h),image_mask,valid)
        return (h,kv) if capture_kv else h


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
        x = torch.cat((visual, self.embedding(text)), 1)
        return x, valid, image_mask, visual.shape[1]

    def finish(self,h,valid,visual_tokens,compute_logits):
        hidden=self.norm(h)
        logits=self.lm_head(hidden[:,visual_tokens:]).float() if compute_logits else None
        return {"hidden":hidden,"valid":valid,"logits":logits,"text_hidden":hidden[:,visual_tokens:]}

    def forward(self,images,text,*,text_mask=None,view_mask=None,compute_logits=False):
        h,valid,image_mask,visual_tokens=self.embed_prefix(images,text,text_mask,view_mask)
        for layer in self.layers: h=layer(h,valid,image_mask)
        return self.finish(h,valid,visual_tokens,compute_logits)

def time_embedding(t, width):
    periods = 0.004 * 1000 ** torch.linspace(0, 1, width // 2, device=t.device)
    angle = t.float()[:, None] * (2 * math.pi) / periods
    return torch.cat((angle.sin(), angle.cos()), -1)

class ActionExpert(nn.Module):
    """One modality-specific Transformer expert with ONE joint attention.

    Separate grouped K/V match the global GQA prefix
    geometry; action Q/output projections and dense FFN have their own weights.
    A learned sink is included in the same softmax as prefix and suffix keys.
    """
    def __init__(self, c, layer):
        super().__init__()
        self.c = c
        self.theta = c.rope_thetas[layer]
        d = c.action_width
        self.n1, self.n2 = RMSNorm(d, c.eps), RMSNorm(d, c.eps)
        self.qa, self.qnorm = nn.Linear(d, c.action_q_rank, bias=False), RMSNorm(c.action_q_rank, c.eps)
        self.qb = nn.Linear(c.action_q_rank, c.heads * c.head_dim, bias=False)
        self.k = nn.Linear(d,c.kv_heads*c.head_dim,bias=False)
        self.v = nn.Linear(d,c.kv_heads*c.head_dim,bias=False)
        self.knorm,self.vnorm = RMSNorm(c.head_dim,c.eps),RMSNorm(c.head_dim,c.eps)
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
        k = rotary(self.knorm(self.k(y).view(b,n,c.kv_heads,c.head_dim)),pos,c.rope_dim,self.theta)
        v = self.vnorm(self.v(y).view(b,n,c.kv_heads,c.head_dim))
        return q, (k,v), (gate, fshift, fscale, fgate), pos

    def finish(self, x, y, modulation, pos):
        c, b, n = self.c, x.shape[0], x.shape[1]
        gate, shift, scale, fgate = modulation
        y = y.reshape(b, n, c.o_groups, -1)
        y = torch.einsum("blgd,grd->blgr", y, self.oa.to(x.dtype))
        x = x + gate.tanh()[:, None] * self.ob(y.flatten(2))
        return x + fgate.tanh()[:, None] * self.ffn(self.n2(x) * (1 + scale[:, None]) + shift[:, None])

    def forward(self,x,cond,prefix_kv,prefix_valid):
        pk,pv=prefix_kv
        q,(ak,av),modulation,pos=self.project(x,cond,pk.shape[1])
        k=torch.cat((pk,ak),1);v=torch.cat((pv,av),1)
        n=x.shape[1]
        suffix=torch.ones(n,n,device=x.device,dtype=torch.bool);suffix[0,1:]=False
        allowed=torch.cat((prefix_valid[:,None].expand(-1,n,-1),suffix[None].expand(x.shape[0],-1,-1)),-1)
        y=grouped_attention(q,k,v,allowed,self.sink,self.c.query_chunk)
        return self.finish(x,y,modulation,pos)

@dataclass
class PrefixCache:
    # Corresponding-layer GQA K/V, NOT projected final hidden; cached once.
    kv: list[tuple[Tensor, Tensor]]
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
        if c.action_layers != c.layers:
            raise ValueError("MoT requires one action expert for every VLM layer")
        self.config = c
        self.backbone, self.action = Backbone(c), ActionMoT(c)

    def prefill(self,images,text,*,text_mask=None,view_mask=None,compute_logits=False):
        h,valid,image_mask,visual_tokens=self.backbone.embed_prefix(images,text,text_mask,view_mask)
        keys=[]
        for layer in self.backbone.layers:
            h,kv=layer(h,valid,image_mask,capture_kv=True)
            keys.append(kv)
        features=self.backbone.finish(h,valid,visual_tokens,compute_logits)
        return PrefixCache(keys,valid),features

    def forward(self,images,text,state,noisy_actions,t,*,text_mask=None,view_mask=None,compute_logits=False):
        if state.shape != (images.shape[0],self.config.action_dim): raise ValueError("state must be [B,action_dim]")
        h,valid,image_mask,visual_tokens=self.backbone.embed_prefix(images,text,text_mask,view_mask)
        a,cond=self.action.embed(state,noisy_actions,t)
        for layer,expert in zip(self.backbone.layers,self.action.blocks):
            h,kv=layer(h,valid,image_mask,capture_kv=True)
            a=expert(a,cond,kv,valid)
        return self.action.decode(a),self.backbone.finish(h,valid,visual_tokens,compute_logits)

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
    handles += [layer.attention.k.register_forward_hook(native_hook) for layer in model.backbone.layers]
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
    for key in ("rope_thetas",):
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
        loss = flow + 0.5 * kd + 0.1 * hidden + 0.1 * ce
        if not torch.isfinite(loss):
            raise AssertionError("Nonfinite training loss")
        if step == 0:
            probes = {"vision": student.backbone.vision.patch.weight,
                      "vlm_embedding": student.backbone.embedding.weight,
                      "action_head": student.action.out.weight}
            probes.update({f"prefix_k_{i}": layer.attention.k.weight
                           for i, layer in enumerate(student.backbone.layers)})
            probes.update({f"prefix_v_{i}": layer.attention.v.weight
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
                               "action": student.action.out.weight.grad.abs().sum().item(),
                               "vlm_residual_norm": student.backbone.layers[0].n1.weight.grad.abs().sum().item(),
                               "lm_head": student.backbone.lm_head.weight.grad.abs().sum().item()}
            assert all(value > 0 for value in gradient_checks.values()), gradient_checks
            assert all(p.grad is None for p in teacher.parameters())
        optimizer.step()
        row = {"step": step + 1, "total": loss.item(), "flow": flow.item(), "kd_kl": kd.item(),
               "hidden": hidden.item(), "ce": ce.item(),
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
    with torch.device("meta"): model=VLA(c)
    count=sum(p.numel() for p in model.parameters())
    vlm=sum(p.numel() for p in model.backbone.parameters())
    action=sum(p.numel() for p in model.action.parameters())
    blocks=sum(p.numel() for p in model.action.blocks.parameters())
    groups={"vision":sum(p.numel() for p in model.backbone.vision.parameters()),
            "embedding_lm_head":sum(p.numel() for m in (model.backbone.embedding,model.backbone.lm_head) for p in m.parameters()),
            "action_module":action}
    groups["vlm_transformer_other"]=count-sum(groups.values())
    return {"config":asdict(c),"architecture":ARCHITECTURE,"parameters":count,"billions":count/1e9,
            "vlm_parameters":vlm,"action_module_parameters":action,"action_blocks_parameters":blocks,
            "action_interface_parameters":action-blocks,"groups":groups,
            "vlm_residual":"ordinary additive pre-norm; no mHC", "weights_bf16_gib":count*2/2**30,
            "prefix_tokens_range":[3*c.image_tokens+100,16*c.image_tokens+200],
            "validation":"actual registered meta parameters; no full-size numeric inference"}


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

def run_gqa_checks(model,device):
    """Compare grouped implementation with an independent expanded-head SDPA.

    The full prefix+suffix matrix tests the modality mask and SINGLE softmax,
    including unequal Q/KV head counts, padding, learned sinks and a prefix
    longer than the old tiny SWA window. No oracle calls grouped_attention.
    """
    c=model.config;model.eval();torch.manual_seed(20261119)
    b,pn,an=2,23,5
    prefix=model.backbone.layers[0].attention;expert=model.action.blocks[0]
    p=torch.randn(b,pn,c.width,device=device);a=torch.randn(b,an,c.action_width,device=device)
    cond=torch.randn(b,c.action_width,device=device)
    valid=torch.ones(b,pn,dtype=torch.bool,device=device);valid[0,-2:]=False
    with torch.inference_mode():
        pq,pk,pv=prefix.project(p)
        aq,(ak,av),modulation,apos=expert.project(a,cond,pn)
        q=torch.cat((pq,aq),1).transpose(1,2)
        k=torch.cat((pk,ak,torch.zeros(b,1,c.kv_heads,c.head_dim,device=device)),1)
        v=torch.cat((pv,av,torch.zeros_like(k[:,:1])),1)
        repeat=c.heads//c.kv_heads
        k=k.repeat_interleave(repeat,2).transpose(1,2)
        v=v.repeat_interleave(repeat,2).transpose(1,2)
        allowed=torch.zeros(b,pn+an,pn+an+1,dtype=torch.bool,device=device)
        pos=torch.arange(pn,device=device)
        allowed[:,:pn,:pn]=(pos[None]<=pos[:,None])[None] & valid[:,None]
        allowed[:,pn:,:pn]=valid[:,None]
        allowed[:,pn:,pn:pn+an]=True;allowed[:,pn,pn+1:pn+an]=False
        allowed[:,:,-1]=True
        bias=torch.zeros(b,c.heads,pn+an,pn+an+1,device=device).masked_fill(~allowed[:,None],-torch.inf)
        bias[:,:,:pn,-1]=prefix.sink[None,:,None]
        bias[:,:,pn:,-1]=expert.sink[None,:,None]
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=bias).transpose(1,2)
        expected=expert.finish(a,y[:,pn:],modulation,apos)
        actual=expert(a,cond,(pk,pv),valid)
        torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
        py=y[:,:pn].reshape(b,pn,c.o_groups,-1)
        py=prefix.ob(torch.einsum('blgd,grd->blgr',py,prefix.oa).flatten(2))*valid[...,None]
        native=prefix(p,valid)
        torch.testing.assert_close(native,py,atol=3e-6,rtol=2e-5)
        # Explicitly prove that an old position outside a 16-token window is read.
        changed=pv.clone();changed[:,0]+=2
        causal=(pos[None]<=pos[:,None])[None].expand(b,-1,-1)
        normal=grouped_attention(pq,pk,pv,causal,prefix.sink,c.query_chunk)
        altered=grouped_attention(pq,pk,changed,causal,prefix.sink,c.query_chunk)
        distant=(altered[:,-1]-normal[:,-1]).abs().max().item()
        assert distant>1e-5,distant
        images,text,state=dummy_inputs(c,2,3,100,device)
        noise=torch.randn(2,50,c.action_dim,device=device);t=torch.tensor([.3,.7],device=device)
        tm=torch.ones_like(text,dtype=torch.bool);vm=torch.ones(2,3,dtype=torch.bool,device=device)
        tm[0,-9:]=False;vm[0,1]=False
        cache,features=model.prefill(images,text,text_mask=tm,view_mask=vm,compute_logits=True)
        expected_shape=(2,3*c.image_tokens+100,c.kv_heads,c.head_dim)
        assert all(tuple(k.shape)==tuple(v.shape)==expected_shape for k,v in cache.kv)
        cached=model.action(state,noise,t,cache)
        joint,jf=model(images,text,state,noise,t,text_mask=tm,view_mask=vm,compute_logits=True)
        torch.testing.assert_close(cached,joint,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(features['hidden'],jf['hidden'],atol=1e-5,rtol=1e-5)
        _,changed_f=model(images,text,state+8,-noise,1-t,text_mask=tm,view_mask=vm)
        torch.testing.assert_close(jf['hidden'],changed_f['hidden'],atol=0,rtol=0)
        ca=model.sample_actions(images,text,state,noise=noise,text_mask=tm,view_mask=vm)
        ja=model.sample_actions(images,text,state,noise=noise,text_mask=tm,view_mask=vm,use_cache=False)
        torch.testing.assert_close(ca,ja,atol=2e-5,rtol=2e-5)
        effects=[]
        for i,(k,v) in enumerate(cache.kv):
            row={}
            for which in ('k','v'):
                keys=list(cache.kv)
                keys[i]=(k+.2*torch.randn_like(k),v) if which=='k' else (k,v+.2*torch.randn_like(v))
                difference=(model.action(state,noise,t,PrefixCache(keys,cache.valid))-cached).abs().max().item()
                assert difference>1e-7,(i,which,difference)
                row[which]=difference
            effects.append(row)
    return {'status':'passed','prefix_oracle_max_abs':(native-py).abs().max().item(),
            'joint_softmax_oracle_max_abs':(actual-expected).abs().max().item(),
            'outside_old_window_value_effect':distant,'cache_shape_per_k_or_v':list(expected_shape),
            'cached_joint_velocity_max_abs':(cached-joint).abs().max().item(),
            'cached_joint_ten_step_max_abs':(ca-ja).abs().max().item(),
            'prefix_independent_of_state_actions_time':True,'per_layer_k_v_interventions':effects,
            'q_heads':c.heads,'kv_heads':c.kv_heads,'euler_steps':10}

def run_tests(device,artifacts):
    torch.set_num_threads(4);torch.manual_seed(20261119)
    c=get_config('tiny');artifacts=Path(artifacts);checkpoint=artifacts/'test_student.pt'
    teacher_path=artifacts/'dummy_teacher.pt';save_checkpoint(teacher_path,VLA(get_config('tiny_teacher')))
    model,training=train_dummy(c,device=device,steps=5,checkpoint=checkpoint,teacher_checkpoint=teacher_path)
    training['teacher_kind']='saved random dummy teacher; no pretrained weights'
    assert training['history'][-1]['total']<training['history'][0]['total']
    records=[]
    cases=[(b,v,t) for v in range(3,17) for t in (100,200) for b in (1,2)]+[(2,8,150)]
    with torch.inference_mode():
        for batch,views,length in cases:
            inputs=dummy_inputs(c,batch,views,length,device);sync(device);start=time.perf_counter()
            out,counts=checked_sample_actions(model,*inputs);sync(device)
            assert out.shape==(batch,50,32) and torch.isfinite(out).all()
            records.append({'batch':batch,'views':views,'text_tokens':length,'image_size':c.image_size,
                            'prefix_tokens':views*c.image_tokens+length,'output_shape':list(out.shape),
                            'euler_steps':counts['velocity_predictions'],'observed_calls':counts,'seconds':time.perf_counter()-start})
        images,text,state=dummy_inputs(c,2,3,100,device);noise=torch.randn(2,50,32,device=device)
        tm=torch.ones_like(text,dtype=torch.bool);vm=torch.ones(2,3,dtype=torch.bool,device=device)
        tm[0,-11:]=False;vm[0,1]=False
        out=model.sample_actions(images,text,state,noise=noise,text_mask=tm,view_mask=vm)
        singles=torch.cat([model.sample_actions(images[i:i+1],text[i:i+1],state[i:i+1],noise=noise[i:i+1],text_mask=tm[i:i+1],view_mask=vm[i:i+1]) for i in range(2)])
        torch.testing.assert_close(out,singles,atol=1e-4,rtol=1e-4)
        ci,ct=images.clone(),text.clone();ci[0,1]=99;ct[0,-11:]=(ct[0,-11:]+19)%c.vocab_size
        changed=model.sample_actions(ci,ct,state,noise=noise,text_mask=tm,view_mask=vm)
        torch.testing.assert_close(out,changed,atol=1e-4,rtol=1e-4)
        restored,data=load_checkpoint(checkpoint,device);restored.eval()
        ro=restored.sample_actions(images,text,state,noise=noise,text_mask=tm,view_mask=vm)
        torch.testing.assert_close(out,ro,atol=2e-6,rtol=1e-5)
        assert all(torch.equal(value,restored.state_dict()[name]) for name,value in model.state_dict().items())
        a=model.backbone(images,text,text_mask=tm,view_mask=vm)
        later=text.clone();later[:,-20:]=(later[:,-20:]+5)%c.vocab_size
        z=model.backbone(images,later,text_mask=tm,view_mask=vm)
        cutoff=3*c.image_tokens+80
        torch.testing.assert_close(a['hidden'][:,:cutoff],z['hidden'][:,:cutoff],atol=1e-5,rtol=1e-5)
        assert all(not hasattr(l,'attn_mix') and not hasattr(l,'engram') for l in model.backbone.layers)
    with torch.inference_mode():
        probe_images,_,_=dummy_inputs(c,1,3,100,device)
        per_image=(c.image_size//c.patch_size)**2+(c.image_size//c.patch_size)+2
        assert c.image_tokens==per_image
        assert model.backbone.vision(probe_images).shape==(1,3*per_image,c.width)
    gqa_checks=run_gqa_checks(model,device)
    # No full-parameter numeric test. Same real input sizes, tiny widths only.
    stress=[];full_c=replace(c,image_size=546,query_chunk=32);full_model=VLA(full_c).to(device).eval()
    with torch.inference_mode():
        for batch,views,length in ((1,3,100),(2,3,200),(1,16,100),(2,16,200)):
            inputs=dummy_inputs(full_c,batch,views,length,device);sync(device);start=time.perf_counter()
            actions,counts=checked_sample_actions(full_model,*inputs);sync(device)
            assert actions.shape==(batch,50,32) and torch.isfinite(actions).all()
            stress.append({'batch':batch,'views':views,'text_tokens':length,'image_size':546,
                           'prefix_tokens':views*full_c.image_tokens+length,'output_shape':list(actions.shape),
                           'euler_steps':counts['velocity_predictions'],'observed_calls':counts,'seconds':time.perf_counter()-start})
    bad=artifacts/'old_schema_probe.pt'
    rejected=[]
    schemas=[('mot-1.0.0','deepseek-layer-paired-mot'),
             ('mot-gqa-1.0.0','layer-paired-mot-causal-global-gqa'),
             ('mot-gqa-plain-2.0.0','mot-causal-gqa-ordinary-residual'),
             ('dual-gqa-plain-1.0.0','dual-system-causal-gqa-ordinary-residual'),
             ('mot-gqa-plain-no-engram-3.0.0','mot-causal-gqa-ordinary-residual-no-engram'),
             ('dual-gqa-plain-no-engram-2.0.0','dual-system-causal-gqa-ordinary-residual-no-engram'),
             ('mot-gqa-full-patches-4.0.0','mot-causal-gqa-ordinary-residual-full-patches'),
             ('dual-gqa-full-patches-3.0.0','dual-system-causal-gqa-ordinary-residual-full-patches')]
    for version,architecture in schemas:
        if architecture==ARCHITECTURE:continue
        torch.save({'version':version,'architecture':architecture},bad)
        try:load_checkpoint(bad)
        except ValueError:rejected.append(architecture)
        else:raise AssertionError('Incompatible checkpoint was accepted')
    return {'status':'passed','environment':environment(),'device':str(device),'tested_config':asdict(c),
            'training':training,'matrix_cases':len(records),'cases':records,'full_resolution_cases':stress,
            'gqa_checks':gqa_checks,'checks':{'batch_single_max_abs':(out-singles).abs().max().item(),
            'padding_invariance':True,'checkpoint_state_exact':True,'checkpoint_output_max_abs':(out-ro).abs().max().item(),
            'causal_no_future_leakage':True,'ordinary_residual_no_mhc':True,'engram_removed':True,'no_patch_token_merge':True,'incompatible_checkpoint_architectures_rejected':rejected,
            'all_gradient_checks_passed':True,'consistency_test_euler_steps':10},
            'large_models':[parameter_report(get_config(n)) for n in ('student30b','student300b')]}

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
