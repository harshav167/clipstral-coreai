"""Core AI GPU PyTorch modules for Mistral-Multimodal-Embed-1B.

Uses `coreai_torch.composite_ops` (`RMSNorm`, `RoPE`, `SDPA`) with `EXTERNALIZE_SPECS`
so `TorchConverter.add_pytorch_module` emits composite `rms_norm`, `rope`, and
`scaled_dot_product_attention` ops.

Supports ablation/optimization flags:
- `fuse_qkv_mlp`: fuse Q/K/V into one Linear and SwiGLU gate/up into one Linear (7 -> 4 GEMMs/layer).
- `vision_rope_fp16`: apply Vision 2D interleaved RoPE directly in input dtype (FP16) without FP32 round-trips.
"""

from __future__ import annotations

import math
from typing import Any

import coreai_torch
import coreai_torch.composite_ops as c_ops
import torch
from torch import nn

EXTERNALIZE_SPECS: list[type | coreai_torch.ExternalizeSpec] = [
    coreai_torch.ExternalizeSpec(
        target_class=c_ops.RMSNormImpl,
        composite_op_name="rms_norm",
        composite_attrs=["axes", "eps"],
    ),
    coreai_torch.ExternalizeSpec(
        target_class=c_ops.RoPE,
        composite_op_name="rope",
        composite_attrs=["scale", "base", "dims", "interleaved"],
    ),
    coreai_torch.ExternalizeSpec(
        target_class=c_ops.SDPA,
        composite_op_name="scaled_dot_product_attention",
        composite_attrs=["scale", "is_causal", "window_size"],
    ),
]


# ---------------------------------------------------------------------------
# Host-side RoPE & patch-blocking helpers
# ---------------------------------------------------------------------------


def extract_blocked_patches(
    pixel_values: torch.Tensor, patch_size: int = 14
) -> tuple[torch.Tensor, int, int]:
    """Convert (B, 3, H, W) image tensor into 2x2 super-patch blocked (B, N_patches, 3*P*P)."""
    bsz, c, h, w = pixel_values.shape
    assert c == 3 and h % (patch_size * 2) == 0 and w % (patch_size * 2) == 0
    gh, gw = h // patch_size, w // patch_size
    x = pixel_values.reshape(bsz, 3, gh // 2, 2, patch_size, gw // 2, 2, patch_size)
    x = x.permute(0, 2, 5, 3, 6, 1, 4, 7).contiguous()
    return x.reshape(bsz, gh * gw, 3 * patch_size * patch_size), gh, gw


def precompute_vision_rope_2d_blocked(
    grid_h: int,
    grid_w: int,
    head_dim: int = 128,
    theta: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D interleaved RoPE (cos, sin) in 2x2 super-patch block order, shape (1, gh*gw, head_dim//2)."""
    freqs = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
    )
    h = torch.arange(grid_h, dtype=torch.float32)
    w = torch.arange(grid_w, dtype=torch.float32)
    freqs_h = torch.outer(h, freqs[0::2])
    freqs_w = torch.outer(w, freqs[1::2])
    angles_2d = torch.cat(
        [
            freqs_h[:, None, :].expand(grid_h, grid_w, -1),
            freqs_w[None, :, :].expand(grid_h, grid_w, -1),
        ],
        dim=-1,
    )
    angles_blk = (
        angles_2d.reshape(grid_h // 2, 2, grid_w // 2, 2, head_dim // 2)
        .permute(0, 2, 1, 3, 4)
        .reshape(1, grid_h * grid_w, head_dim // 2)
    )
    return angles_blk.cos().to(dtype), angles_blk.sin().to(dtype)


def precompute_temporal_rope_3d(
    n_frames: int,
    merged_h: int,
    merged_w: int,
    head_dim: int = 128,
    theta: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D rotate-half RoPE (22/21/21 split) for TemporalTokenEncoder, shape (1, T*mh*mw, head_dim//2)."""
    half = head_dim // 2
    n_h = half // 3
    n_w = half // 3
    n_t = half - n_h - n_w
    n_patches = merged_h * merged_w
    patch_index = torch.arange(n_patches, dtype=torch.long)
    t_pos = torch.arange(n_frames, dtype=torch.long).repeat_interleave(n_patches)
    h_pos = (patch_index // merged_w).repeat(n_frames)
    w_pos = (patch_index % merged_w).repeat(n_frames)

    def _angles(pos: torch.Tensor, n_freqs: int) -> torch.Tensor:
        freqs = theta ** (
            -torch.arange(n_freqs, dtype=torch.float32) / float(max(n_freqs, 1))
        )
        return pos.float()[:, None] * freqs

    phases = torch.cat(
        [_angles(t_pos, n_t), _angles(h_pos, n_h), _angles(w_pos, n_w)], dim=-1
    )
    return phases.cos().to(dtype)[None, :, :], phases.sin().to(dtype)[None, :, :]


# ---------------------------------------------------------------------------
# Trace-clean composite building blocks
# ---------------------------------------------------------------------------


def apply_interleaved_rope_2d(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, native_dtype: bool = False
) -> torch.Tensor:
    """Real-valued interleaved adjacent-pair RoPE for Vision 2D.

    x:   (B, H, S, D)
    cos: (1, 1, S, D//2)
    sin: (1, 1, S, D//2)
    """
    if native_dtype:
        bsz, n_heads, seqlen, head_dim = x.shape
        xr = x.reshape(bsz, n_heads, seqlen, head_dim // 2, 2)
        x1, x2 = xr.unbind(dim=-1)
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        return torch.stack((y1, y2), dim=-1).reshape(bsz, n_heads, seqlen, head_dim)
    x1 = x[..., 0::2].float()
    x2 = x[..., 1::2].float()
    c = cos.float()
    s = sin.float()
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)


def apply_rotate_half_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate-half RoPE for TemporalTokenEncoder."""
    half = x.shape[-1] // 2
    first = x[..., :half]
    second = x[..., half:]
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    return torch.cat((first * c - second * s, first * s + second * c), dim=-1)


class CoreAISwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, fused: bool = False) -> None:
        super().__init__()
        self.fused = fused
        if fused:
            self.gate_up_proj = nn.Linear(dim, hidden_dim * 2, bias=False)
        else:
            self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
            self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            g, u = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(torch.nn.functional.silu(g) * u)
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class TextAttentionGPU(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        rope_theta: float,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.fused = fused
        inner = n_heads * head_dim
        if fused:
            self.qkv_proj = nn.Linear(dim, inner * 3, bias=False)
        else:
            self.q_proj = nn.Linear(dim, inner, bias=False)
            self.k_proj = nn.Linear(dim, inner, bias=False)
            self.v_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self.rope = c_ops.RoPE(dims=head_dim, base=rope_theta, interleaved=True)
        self.sdpa = c_ops.SDPA(scale=1.0 / math.sqrt(head_dim), is_causal=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        if self.fused:
            q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
        q = q.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.rope(q)
        k = self.rope(k)
        out = self.sdpa(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, seqlen, self.n_heads * self.head_dim)
        return self.o_proj(out)


class TextBlockGPU(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        hidden_dim: int,
        eps: float,
        rope_theta: float,
        fused: bool = False,
    ) -> None:
        super().__init__()
        self.input_layernorm = c_ops.RMSNorm(dim, eps=eps)
        self.self_attn = TextAttentionGPU(
            dim, n_heads, head_dim, rope_theta, fused=fused
        )
        self.post_attention_layernorm = c_ops.RMSNorm(dim, eps=eps)
        self.mlp = CoreAISwiGLUMLP(dim, hidden_dim, fused=fused)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class VisionAttentionGPU(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        fused: bool = False,
        rope_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.fused = fused
        self.rope_fp16 = rope_fp16
        inner = n_heads * head_dim
        if fused:
            self.qkv_proj = nn.Linear(dim, inner * 3, bias=False)
        else:
            self.q_proj = nn.Linear(dim, inner, bias=False)
            self.k_proj = nn.Linear(dim, inner, bias=False)
            self.v_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self.sdpa = c_ops.SDPA(scale=1.0 / math.sqrt(head_dim), is_causal=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        if self.fused:
            q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
        q = q.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_interleaved_rope_2d(q, cos, sin, native_dtype=self.rope_fp16)
        k = apply_interleaved_rope_2d(k, cos, sin, native_dtype=self.rope_fp16)
        out = self.sdpa(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, seqlen, self.n_heads * self.head_dim)
        return self.o_proj(out)


class VisionBlockGPU(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        hidden_dim: int,
        eps: float,
        fused: bool = False,
        rope_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.input_layernorm = c_ops.RMSNorm(dim, eps=eps)
        self.self_attn = VisionAttentionGPU(
            dim, n_heads, head_dim, fused=fused, rope_fp16=rope_fp16
        )
        self.post_attention_layernorm = c_ops.RMSNorm(dim, eps=eps)
        self.mlp = CoreAISwiGLUMLP(dim, hidden_dim, fused=fused)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# ---------------------------------------------------------------------------
# 1. Text Tower
# ---------------------------------------------------------------------------


class ClipstralTextGPU(nn.Module):
    def __init__(self, cfg: dict[str, Any], fuse_qkv_mlp: bool = False) -> None:
        super().__init__()
        self.fuse_qkv_mlp = fuse_qkv_mlp
        self.dim = int(cfg["text_dim"])
        self.n_heads = int(cfg["text_num_attention_heads"])
        self.head_dim = int(cfg["text_head_dim"])
        self.hidden_dim = int(cfg["text_intermediate_size"])
        self.eps = float(cfg["text_norm_eps"])
        self.rope_theta = float(cfg["text_rope_theta"])
        self.vocab_size = int(cfg["text_vocab_size"])
        self.projection_dim = int(cfg["projection_dim"])

        self.embed_tokens = nn.Embedding(self.vocab_size, self.dim)
        self.layers = nn.ModuleList(
            TextBlockGPU(
                self.dim,
                self.n_heads,
                self.head_dim,
                self.hidden_dim,
                self.eps,
                self.rope_theta,
                fused=fuse_qkv_mlp,
            )
            for _ in range(int(cfg["text_num_hidden_layers"]))
        )
        self.norm = c_ops.RMSNorm(self.dim, eps=self.eps)
        self.text_projection = nn.Linear(self.dim, self.projection_dim, bias=False)

    def forward(self, input_ids: torch.Tensor, eos_index: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        idx = eos_index.to(torch.long).reshape(1, 1, 1).expand(1, 1, self.dim)
        pooled = torch.gather(x, dim=1, index=idx).squeeze(1)
        return self.text_projection(pooled).float()


# ---------------------------------------------------------------------------
# 2. Vision Tower
# ---------------------------------------------------------------------------


class ClipstralVisionBackboneGPU(nn.Module):
    def __init__(
        self,
        cfg: dict[str, Any],
        fuse_qkv_mlp: bool = False,
        vision_rope_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.fuse_qkv_mlp = fuse_qkv_mlp
        self.vision_rope_fp16 = vision_rope_fp16
        self.dim = int(cfg["vision_dim"])
        self.n_heads = int(cfg["vision_num_attention_heads"])
        self.head_dim = int(cfg["vision_head_dim"])
        self.hidden_dim = int(cfg["vision_intermediate_size"])
        self.eps = float(cfg["vision_norm_eps"])
        self.patch_size = int(cfg["patch_size"])
        self.spatial_merge_size = int(cfg["spatial_merge_size"])
        self.projection_dim = int(cfg["projection_dim"])

        patch_dim = int(cfg["num_channels"]) * self.patch_size * self.patch_size
        self.patch_proj = nn.Linear(patch_dim, self.dim, bias=False)
        self.ln_pre = (
            c_ops.RMSNorm(self.dim, eps=self.eps)
            if cfg.get("ln_pre", True)
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            VisionBlockGPU(
                self.dim,
                self.n_heads,
                self.head_dim,
                self.hidden_dim,
                self.eps,
                fused=fuse_qkv_mlp,
                rope_fp16=vision_rope_fp16,
            )
            for _ in range(int(cfg["vision_num_hidden_layers"]))
        )
        self.pre_mm_projector_norm = c_ops.RMSNorm(self.dim, eps=self.eps)
        self.merging_layer = nn.Linear(
            self.dim * (self.spatial_merge_size**2), self.dim, bias=False
        )
        self.contrastive_pre_norm = c_ops.RMSNorm(self.dim, eps=self.eps)
        self.visual_projection = nn.Linear(self.dim, self.projection_dim, bias=False)

    def encode_patches_4d(
        self,
        patches_4d: torch.Tensor,
        rope_cos_4d: torch.Tensor,
        rope_sin_4d: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_merged, _, pdim = patches_4d.shape
        n_patches = n_merged * 4
        patches = patches_4d.reshape(bsz, n_patches, pdim)
        # rope_cos_4d has batch=1 so it broadcasts across arbitrary video frame batch B
        cos = rope_cos_4d.reshape(1, 1, n_patches, self.head_dim // 2)
        sin = rope_sin_4d.reshape(1, 1, n_patches, self.head_dim // 2)
        x = self.patch_proj(patches.to(self.patch_proj.weight.dtype))
        x = self.ln_pre(x)
        if self.vision_rope_fp16:
            cos = cos.to(x.dtype)
            sin = sin.to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.pre_mm_projector_norm(x)
        x = (
            x.reshape(bsz, n_merged, 4, self.dim)
            .permute(0, 1, 3, 2)
            .reshape(bsz, n_merged, self.dim * 4)
        )
        return self.merging_layer(x)

    def encode_image_4d(
        self,
        patches_4d: torch.Tensor,
        rope_cos_4d: torch.Tensor,
        rope_sin_4d: torch.Tensor,
    ) -> torch.Tensor:
        merged = self.encode_patches_4d(patches_4d, rope_cos_4d, rope_sin_4d)
        x = self.contrastive_pre_norm(merged)
        pooled = x.amax(dim=1)
        return self.visual_projection(pooled).float()


class ClipstralVisionImageEntryGPU(nn.Module):
    def __init__(self, backbone: ClipstralVisionBackboneGPU) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self, patches: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        return self.backbone.encode_image_4d(patches, rope_cos, rope_sin)


class ClipstralVisionPatchesEntryGPU(nn.Module):
    def __init__(self, backbone: ClipstralVisionBackboneGPU) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(
        self, patches: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        return self.backbone.encode_patches_4d(patches, rope_cos, rope_sin).float()


# ---------------------------------------------------------------------------
# 3. Temporal Video Tower
# ---------------------------------------------------------------------------


class CoreAITemporalBlock(nn.Module):
    def __init__(
        self, dim: int, n_heads: int, mlp_ratio: float, fused: bool = False
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.fused = fused
        mlp_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        if fused:
            self.qkv_proj = nn.Linear(dim, dim * 3, bias=True)
        else:
            self.q_proj = nn.Linear(dim, dim, bias=True)
            self.k_proj = nn.Linear(dim, dim, bias=True)
            self.v_proj = nn.Linear(dim, dim, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.sdpa = c_ops.SDPA(scale=1.0 / math.sqrt(self.head_dim), is_causal=False)
        self.norm2 = nn.LayerNorm(dim)
        self.c_fc = nn.Linear(dim, mlp_dim, bias=True)
        self.c_proj = nn.Linear(mlp_dim, dim, bias=True)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = torch.nn.functional.layer_norm(
            x.float(),
            (dim,),
            self.norm1.weight.float(),
            self.norm1.bias.float(),
            self.norm1.eps,
        ).to(x.dtype)
        if self.fused:
            q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
        else:
            q = self.q_proj(h)
            k = self.k_proj(h)
            v = self.v_proj(h)
        q = q.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rotate_half_rope(q, cos, sin)
        k = apply_rotate_half_rope(k, cos, sin)
        attn = self.sdpa(q, k, v)
        x = x + self.out_proj(attn.transpose(1, 2).reshape(bsz, seqlen, dim))
        h2 = torch.nn.functional.layer_norm(
            x.float(),
            (dim,),
            self.norm2.weight.float(),
            self.norm2.bias.float(),
            self.norm2.eps,
        ).to(x.dtype)
        z = self.c_fc(h2).float()
        g = (0.5 * z * (1.0 + torch.erf(z * 0.7071067690849304))).to(x.dtype)
        return x + self.c_proj(g)


class ClipstralTemporalGPU(nn.Module):
    def __init__(self, cfg: dict[str, Any], fuse_qkv_mlp: bool = False) -> None:
        super().__init__()
        self.fuse_qkv_mlp = fuse_qkv_mlp
        self.dim = int(cfg["vision_dim"])
        self.n_heads = int(cfg["temporal_num_attention_heads"])
        self.mlp_ratio = float(cfg["temporal_mlp_ratio"])
        self.eps = float(cfg["vision_norm_eps"])
        self.projection_dim = int(cfg["projection_dim"])

        self.blocks = nn.ModuleList(
            CoreAITemporalBlock(
                self.dim, self.n_heads, self.mlp_ratio, fused=fuse_qkv_mlp
            )
            for _ in range(int(cfg["temporal_num_hidden_layers"]))
        )
        self.norm = nn.LayerNorm(self.dim)
        self.contrastive_pre_norm = c_ops.RMSNorm(self.dim, eps=self.eps)
        self.visual_projection = nn.Linear(self.dim, self.projection_dim, bias=False)

    def forward(
        self, frame_tokens: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        w: Any = self.blocks[0].qkv_proj if self.fuse_qkv_mlp else self.blocks[0].q_proj
        x = frame_tokens.to(w.weight.dtype)
        cos = rope_cos.unsqueeze(1)
        sin = rope_sin.unsqueeze(1)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = torch.nn.functional.layer_norm(
            x.float(),
            (self.dim,),
            self.norm.weight.float(),
            self.norm.bias.float(),
            self.norm.eps,
        ).to(x.dtype)
        x = self.contrastive_pre_norm(x)
        pooled = x.amax(dim=1)
        return self.visual_projection(pooled).float()


# ---------------------------------------------------------------------------
# Strict weight loaders (supports both fused and unfused architectures)
# ---------------------------------------------------------------------------


def _fuse_layer_state(
    mapped: dict[str, torch.Tensor], n_layers: int, prefix: str = "layers"
) -> dict[str, torch.Tensor]:
    out = dict(mapped)
    for i in range(n_layers):
        p = f"{prefix}.{i}."
        q_k, k_k, v_k = (
            f"{p}self_attn.q_proj.weight",
            f"{p}self_attn.k_proj.weight",
            f"{p}self_attn.v_proj.weight",
        )
        if q_k in out:
            out[f"{p}self_attn.qkv_proj.weight"] = torch.cat(
                [out.pop(q_k), out.pop(k_k), out.pop(v_k)], dim=0
            )
        g_k, u_k = f"{p}mlp.gate_proj.weight", f"{p}mlp.up_proj.weight"
        if g_k in out:
            out[f"{p}mlp.gate_up_proj.weight"] = torch.cat(
                [out.pop(g_k), out.pop(u_k)], dim=0
            )
    return out


def load_text_weights(model: ClipstralTextGPU, state: dict[str, torch.Tensor]) -> None:
    mapped = {
        k.removeprefix("text_model."): v
        for k, v in state.items()
        if k.startswith("text_model.")
    }
    if model.fuse_qkv_mlp:
        mapped = _fuse_layer_state(mapped, len(model.layers))
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not missing and not unexpected, (
        f"Text weight mismatch: missing={missing}, unexpected={unexpected}"
    )


def load_vision_weights(
    model: ClipstralVisionBackboneGPU, state: dict[str, torch.Tensor]
) -> None:
    mapped: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not k.startswith("vision_model."):
            continue
        sub = k.removeprefix("vision_model.")
        if sub == "patch_conv.weight":
            mapped["patch_proj.weight"] = v.reshape(v.shape[0], -1)
        elif sub == "patch_merger.merging_layer.weight":
            mapped["merging_layer.weight"] = v
        else:
            mapped[sub] = v
    if model.fuse_qkv_mlp:
        mapped = _fuse_layer_state(mapped, len(model.layers))
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not missing and not unexpected, (
        f"Vision weight mismatch: missing={missing}, unexpected={unexpected}"
    )


def load_temporal_weights(
    model: ClipstralTemporalGPU, state: dict[str, torch.Tensor]
) -> None:
    mapped: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("temporal_encoder."):
            sub = k.removeprefix("temporal_encoder.")
            sub = sub.replace(".mlp.c_fc.", ".c_fc.").replace(
                ".mlp.c_proj.", ".c_proj."
            )
            mapped[sub] = v
        elif k in (
            "vision_model.contrastive_pre_norm.weight",
            "vision_model.visual_projection.weight",
        ):
            mapped[k.removeprefix("vision_model.")] = v
    if model.fuse_qkv_mlp:
        for i in range(len(model.blocks)):
            p = f"blocks.{i}."
            mapped[f"{p}qkv_proj.weight"] = torch.cat(
                [
                    mapped.pop(f"{p}q_proj.weight"),
                    mapped.pop(f"{p}k_proj.weight"),
                    mapped.pop(f"{p}v_proj.weight"),
                ],
                dim=0,
            )
            mapped[f"{p}qkv_proj.bias"] = torch.cat(
                [
                    mapped.pop(f"{p}q_proj.bias"),
                    mapped.pop(f"{p}k_proj.bias"),
                    mapped.pop(f"{p}v_proj.bias"),
                ],
                dim=0,
            )
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not missing and not unexpected, (
        f"Temporal weight mismatch: missing={missing}, unexpected={unexpected}"
    )
