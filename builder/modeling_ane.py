"""ANE `BC1S` `(1, C, 1, S)` PyTorch modules for Mistral-Multimodal-Embed-1B.

Layout and numeric constraints for Neural Engine execution:
- 4D `BC1S` `(1, C, 1, S)` tensors with `1x1 Conv2d` projections.
- FP16-only graph without FP32 scalar literals.
- Power-of-two scaled RMSNorm to avoid FP16 square overflow and subnormal underflow.
- Static bucket shapes per entrypoint.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def _ane_rmsnorm_bc1s(
    x: torch.Tensor, weight_1c11: torch.Tensor, eps_sqrt: float = 0.0031622776
) -> torch.Tensor:
    """FP16-overflow-safe MaxAbsRMSNorm in BC1S `(1, C, 1, S)` layout.

    Divides `x` by `m = amax(|x|) + 1e-4` before squaring so `xn^2` stays in `[0, 1]`
    without overflowing FP16 (`65504`) or underflowing subnormals, while keeping all ops
    strictly in `x.dtype` (no FP32 graph breaks on ANE).
    """
    floor_t = torch.tensor(1e-4, dtype=x.dtype, device=x.device)
    eps_t = torch.tensor(eps_sqrt, dtype=x.dtype, device=x.device)
    m = x.abs().amax(dim=1, keepdim=True) + floor_t
    xn = x / m
    eps_scaled = eps_t / m
    mean_sq = (xn * xn).mean(dim=1, keepdim=True)
    return (xn * torch.rsqrt(mean_sq + eps_scaled * eps_scaled)) * weight_1c11


def _ane_apply_interleaved_rope_bc1s(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_heads: int, head_dim: int
) -> torch.Tensor:
    """Interleaved adjacent-pair RoPE in ANE-friendly 4D `(1, H*D, 1, S)` -> `(n_heads, head_dim, S)`."""
    # x: (n_heads, head_dim, 1, S), cos/sin: (1, head_dim//2, 1, S)
    x_even = x[:, 0::2, :, :]
    x_odd = x[:, 1::2, :, :]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=2).reshape(n_heads, head_dim, 1, -1)


class ANESwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.up_proj = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.down_proj = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        # Explicit sigmoid * g stays in FP16 on ANE (avoids F.silu f32 cast break)
        return self.down_proj((g * torch.sigmoid(g)) * self.up_proj(x))


class ANEAttentionBC1S(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int, is_causal: bool) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.is_causal = is_causal
        self.scale = 1.0 / math.sqrt(head_dim)
        self.q_proj = nn.Conv2d(dim, n_heads * head_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim, n_heads * head_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, n_heads * head_dim, kernel_size=1, bias=False)
        self.o_proj = nn.Conv2d(n_heads * head_dim, dim, kernel_size=1, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seqlen = x.shape[3]
        q = self.q_proj(x).reshape(self.n_heads, self.head_dim, 1, seqlen)
        k = self.k_proj(x).reshape(self.n_heads, self.head_dim, 1, seqlen)
        v = self.v_proj(x).reshape(self.n_heads, self.head_dim, 1, seqlen)

        q = _ane_apply_interleaved_rope_bc1s(q, cos, sin, self.n_heads, self.head_dim)
        k = _ane_apply_interleaved_rope_bc1s(k, cos, sin, self.n_heads, self.head_dim)

        # (H, S, D) @ (H, D, S) -> (H, S, S)
        q_hsd = q.squeeze(2).transpose(1, 2) * self.scale
        k_hds = k.squeeze(2)
        v_hsd = v.squeeze(2).transpose(1, 2)
        scores = torch.bmm(q_hsd, k_hds)
        if causal_mask is not None:
            scores = scores + causal_mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.bmm(attn, v_hsd)  # (H, S, D)
        out_bc1s = out.transpose(1, 2).reshape(
            1, self.n_heads * self.head_dim, 1, seqlen
        )
        return self.o_proj(out_bc1s)


class ANETransformerBlockBC1S(nn.Module):
    def __init__(
        self, dim: int, n_heads: int, head_dim: int, hidden_dim: int, is_causal: bool
    ) -> None:
        super().__init__()
        self.input_norm_w = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.self_attn = ANEAttentionBC1S(dim, n_heads, head_dim, is_causal=is_causal)
        self.post_norm_w = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.mlp = ANESwiGLUMLP(dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            _ane_rmsnorm_bc1s(x, self.input_norm_w), cos, sin, causal_mask
        )
        x = x + self.mlp(_ane_rmsnorm_bc1s(x, self.post_norm_w))
        return x


class ClipstralVisionANE(nn.Module):
    """ANE-native BC1S Vision encoder (`(1, 588, 1, N_patches)` -> `(1, 1024)` / `(1, 1024, 1, N_merged)`).

    Fixed static sequence length per exported entrypoint so ANE compiles cleanly with zero
    dynamic-shape fallback.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.dim = int(cfg["vision_dim"])
        self.n_heads = int(cfg["vision_num_attention_heads"])
        self.head_dim = int(cfg["vision_head_dim"])
        self.hidden_dim = int(cfg["vision_intermediate_size"])
        self.patch_size = int(cfg["patch_size"])
        self.spatial_merge_size = int(cfg["spatial_merge_size"])
        self.projection_dim = int(cfg["projection_dim"])

        patch_dim = int(cfg["num_channels"]) * self.patch_size * self.patch_size
        self.patch_proj = nn.Conv2d(patch_dim, self.dim, kernel_size=1, bias=False)
        self.ln_pre_w = nn.Parameter(torch.ones(1, self.dim, 1, 1))
        self.layers = nn.ModuleList(
            ANETransformerBlockBC1S(
                self.dim, self.n_heads, self.head_dim, self.hidden_dim, is_causal=False
            )
            for _ in range(int(cfg["vision_num_hidden_layers"]))
        )
        self.pre_mm_norm_w = nn.Parameter(torch.ones(1, self.dim, 1, 1))
        self.merging_layer = nn.Conv2d(
            self.dim * 4, self.dim, kernel_size=1, bias=False
        )
        self.contrastive_pre_norm_w = nn.Parameter(torch.ones(1, self.dim, 1, 1))
        self.visual_projection = nn.Conv2d(
            self.dim, self.projection_dim, kernel_size=1, bias=False
        )

    def encode_patches_bc1s(
        self,
        patches_4d: torch.Tensor,
        rope_cos_4d: torch.Tensor,
        rope_sin_4d: torch.Tensor,
    ) -> torch.Tensor:
        # Accept the SAME Swift contract: (1, n_merged, 4, 588) & (1, n_merged, 4, 64)
        _, n_merged, _, pdim = patches_4d.shape
        n_patches = n_merged * 4
        x = (
            patches_4d.reshape(1, n_patches, pdim).transpose(1, 2).unsqueeze(2)
        )  # (1, 588, 1, N)
        cos = (
            rope_cos_4d.to(x.dtype)
            .reshape(1, n_patches, self.head_dim // 2)
            .transpose(1, 2)
            .unsqueeze(2)
        )
        sin = (
            rope_sin_4d.to(x.dtype)
            .reshape(1, n_patches, self.head_dim // 2)
            .transpose(1, 2)
            .unsqueeze(2)
        )

        x = self.patch_proj(x)
        x = _ane_rmsnorm_bc1s(x, self.ln_pre_w)
        for layer in self.layers:
            x = layer(x, cos, sin, None)
        x = _ane_rmsnorm_bc1s(x, self.pre_mm_norm_w)
        # x: (1, 1024, 1, n_merged * 4) -> (1, 1024, n_merged, 4) -> (1, 1024, 4, n_merged) -> (1, 4096, 1, n_merged)
        x = (
            x.reshape(1, self.dim, n_merged, 4)
            .permute(0, 1, 3, 2)
            .reshape(1, self.dim * 4, 1, n_merged)
        )
        return self.merging_layer(x)

    def encode_image(
        self,
        patches_4d: torch.Tensor,
        rope_cos_4d: torch.Tensor,
        rope_sin_4d: torch.Tensor,
    ) -> torch.Tensor:
        merged = self.encode_patches_bc1s(patches_4d, rope_cos_4d, rope_sin_4d)
        x = _ane_rmsnorm_bc1s(merged, self.contrastive_pre_norm_w)
        pooled = x.amax(dim=3, keepdim=True)  # (1, 1024, 1, 1)
        out = self.visual_projection(pooled).reshape(1, self.projection_dim)
        return out


def load_vision_ane_weights(
    model: ClipstralVisionANE, state: dict[str, torch.Tensor]
) -> None:
    def c1x1(w: torch.Tensor) -> torch.Tensor:
        return w.reshape(w.shape[0], -1, 1, 1)

    mapped: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if not k.startswith("vision_model."):
            continue
        sub = k.removeprefix("vision_model.")
        if sub == "patch_conv.weight":
            mapped["patch_proj.weight"] = c1x1(v.reshape(v.shape[0], -1))
        elif sub == "ln_pre.weight":
            mapped["ln_pre_w"] = v.reshape(1, -1, 1, 1)
        elif sub == "pre_mm_projector_norm.weight":
            mapped["pre_mm_norm_w"] = v.reshape(1, -1, 1, 1)
        elif sub == "patch_merger.merging_layer.weight":
            mapped["merging_layer.weight"] = c1x1(v)
        elif sub == "contrastive_pre_norm.weight":
            mapped["contrastive_pre_norm_w"] = v.reshape(1, -1, 1, 1)
        elif sub == "visual_projection.weight":
            mapped["visual_projection.weight"] = c1x1(v)
        elif sub.startswith("layers."):
            parts = sub.split(".")
            li = parts[1]
            rest = ".".join(parts[2:])
            if rest == "input_layernorm.weight":
                mapped[f"layers.{li}.input_norm_w"] = v.reshape(1, -1, 1, 1)
            elif rest == "post_attention_layernorm.weight":
                mapped[f"layers.{li}.post_norm_w"] = v.reshape(1, -1, 1, 1)
            else:
                mapped[f"layers.{li}.{rest}"] = c1x1(v)
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not missing and not unexpected, (
        f"ANE vision weight mismatch: missing={missing}, unexpected={unexpected}"
    )
