"""Pure Gated DeltaNet, hybrid, and pure attention models built from one layer pattern string.

The pattern has one character per layer: ``G`` = Gated DeltaNet mixer, ``A`` = causal attention mixer.
For example ``GGGG`` is the pure recurrent model and ``GGAG`` puts one attention layer at depth 2.
Every layer has the same pre-norm block structure and the same MLP, so models differ only in their mixers.

The attention mixer has an output gate, like the Gated DeltaNet mixer.
That makes the two mixers' parameter counts nearly equal (5 * d * inner each, plus about 2.5% extra in GDN).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    layers: str = "GGGG"
    d_model: int = 128
    num_heads: int = 2
    head_dim: int = 64
    mlp_ratio: int = 4
    vocab_size: int = 64
    rope_base: float = 10000.0

    def __post_init__(self) -> None:
        if not self.layers or set(self.layers) - {"G", "A"}:
            raise ValueError(f"layers must be a non-empty string of 'G' and 'A', got {self.layers!r}")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        inner = cfg.num_heads * cfg.head_dim
        self.num_heads, self.head_dim = cfg.num_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * inner, bias=False)
        self.gate = nn.Linear(cfg.d_model, inner, bias=False)
        self.out = nn.Linear(inner, cfg.d_model, bias=False)
        inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = self._rope(T, x.device)
        q = (q * cos + _rotate_half(q) * sin).to(v.dtype)
        k = (k * cos + _rotate_half(k) * sin).to(v.dtype)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.out(o * torch.sigmoid(self.gate(x)))


class GatedDeltaNetMixer(nn.Module):
    """Thin wrapper around the Flash Linear Attention layer (needs CUDA + Triton)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        from fla.layers import GatedDeltaNet

        self.layer = GatedDeltaNet(
            hidden_size=cfg.d_model,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            expand_v=1.0,
            mode="chunk",
            use_gate=True,
            use_short_conv=True,
            layer_idx=layer_idx,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)[0]


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, kind: str, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.mixer = CausalSelfAttention(cfg) if kind == "A" else GatedDeltaNetMixer(cfg, layer_idx)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        hidden = cfg.mlp_ratio * cfg.d_model
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, cfg.d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ICLModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, kind, i) for i, kind in enumerate(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def mixer_param_count(model: ICLModel) -> dict[str, int]:
    """Parameters per layer mixer, for reporting how closely the architectures are matched."""
    return {
        f"{i}:{kind}": sum(p.numel() for p in block.mixer.parameters())
        for i, (kind, block) in enumerate(zip(model.cfg.layers, model.blocks, strict=True))
    }
