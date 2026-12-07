"""Self-contained ViT backbone for CanViT."""

import contextlib
import logging
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from canvit.core.rope import RoPE, rope_apply_with_prefix

log = logging.getLogger(__name__)


# Backbone blocks whose attention runs on the math SDPA kernel whenever gradients pass through it (``SelfAttention
# .math_sdpa``, on by default since 2026-12-07, Jonathan). In bf16 the flash backward of a block with large q.k logits
# is badly wrong, and its error pushes block 0's W_q / W_k outward under AdamW: the cause of the block-0 logit
# blow-up (DINOv3's block 0 starts at logits ~1e5; exp38 reached ~1e9) and of the late val collapse of long distill
# runs. With block 0 on math the growth stops (+2 % vs +30 % over 12k steps, val equal, no speed cost):
# canvit_claude/canvit/block0_logits/README.md. The memory-efficient backward is worse (NaN / ~1e21) there.
MATH_SDPA_BLOCKS = (0,)


class NormFeatures(NamedTuple):
    patches: Tensor  # [B, H*W, D]
    cls: Tensor  # [B, D]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, embed_dim: int, stride: int | None = None) -> None:
        super().__init__()
        # stride defaults to patch_size (standard non-overlapping patchify). A
        # smaller stride yields overlapping patches: a grid of g = (in-patch)/stride+1
        # patches per side, each still a patch_size x patch_size conv (weights are
        # kernel-shaped, so they're identical/loadable regardless of stride).
        self.stride = stride if stride is not None else patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=self.stride)

    def forward(self, x: Tensor) -> tuple[Tensor, int, int]:
        x = self.proj(x)  # [B, D, H, W]
        H, W = x.shape[2], x.shape[3]
        return x.flatten(2).transpose(1, 2), H, W  # [B, H*W, D]


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        mask = torch.ones(dim * 3)
        mask[dim : 2 * dim] = 0
        self.register_buffer("_bias_mask", mask, persistent=False)
        self.proj = nn.Linear(dim, dim)

    _bias_mask: Tensor

    math_sdpa: bool = False
    """Run this layer's attention on the math SDPA kernel whenever gradients pass through it (q, k or v requires
    grad: training steps that train the backbone, or anything upstream of it, or modulate it), forward and
    backward; calls without gradients (eval, ``no_grad``, a frozen backbone with nothing trainable before it) keep
    the default kernels, so validation numbers are unchanged. ``ViTBackbone`` sets it on ``MATH_SDPA_BLOCKS``
    (block 0); the harness switch ``--opts.no-block0-math-sdpa`` turns it off. Not a parameter, not saved."""

    def _sdpa(self, q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        math = self.math_sdpa and (q.requires_grad or k.requires_grad or v.requires_grad)
        with sdpa_kernel([SDPBackend.MATH]) if math else contextlib.nullcontext():
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)

    def _qkv(self, x: Tensor, rope: RoPE | None) -> tuple[Tensor, Tensor, Tensor]:
        """q, k, v [B, H, N, D_h]; RoPE on q and k when given (prefix tokens unrotated)."""
        B, N, D = x.shape
        assert self.qkv.bias is not None
        qkv = F.linear(x, self.qkv.weight, self.qkv.bias * self._bias_mask).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]  # [B, H, N, D_h]
        if rope is not None:
            q = rope_apply_with_prefix(x=q, rope=rope)
            k = rope_apply_with_prefix(x=k, rope=rope)
        return q, k, v

    def forward(self, x: Tensor, rope: RoPE, key_mask: Tensor | None = None) -> Tensor:
        """``key_mask`` [B, N] bool (True = may be attended to): padding tokens excluded as keys (prompt-cued
        search's prompt tokens). None = every token, the historical call."""
        B, N, D = x.shape
        q, k, v = self._qkv(x, rope)
        if key_mask is None:
            out = self._sdpa(q, k, v)
        else:
            out = self._sdpa(q, k, v, attn_mask=key_mask[:, None, None, :])
        return self.proj(out.transpose(1, 2).reshape(B, N, D))

    def forward_with_readers(self, x: Tensor, rope: RoPE, readers: Tensor) -> tuple[Tensor, Tensor]:
        """``forward(x)`` (the same ops on the same tensor), plus READ-ONLY tokens ``readers``
        [B, K, D] that attend to x and to themselves while nothing in x attends to them.
        Readers are positionless (no RoPE), like the other prefix tokens."""
        B, N, D = x.shape
        K = readers.shape[1]
        q, k, v = self._qkv(x, rope)
        out_x = self._sdpa(q, k, v)
        q_r, k_r, v_r = self._qkv(readers, None)
        out_r = self._sdpa(q_r, torch.cat([k, k_r], dim=2), torch.cat([v, v_r], dim=2))
        return (self.proj(out_x.transpose(1, 2).reshape(B, N, D)),
                self.proj(out_r.transpose(1, 2).reshape(B, K, D)))


class ViTBlock(nn.Module):
    """Pre-norm transformer block.

    Standard (``modulated=False``): LayerNorm-affine + LayerScale residual --
    CanViT's current block, unchanged.

    Modulated (``modulated=True``): no LayerNorm affine and no LayerScale;
    instead ``forward`` takes raw per-token modulation ``mod`` (``[n_tokens,
    6*D]``) and applies adaLN-zero -- ``gamma = 1 + raw``, ``beta = raw``, and a
    residual gate ``alpha = layerscale_init + raw`` -- to the attn and mlp
    branches. With ``mod=None`` (or all-zero raw) this reproduces the standard
    block's init behavior exactly (``x + layerscale_init * sublayer(LN(x))``).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float,
        layerscale_init: float,
        *,
        modulated: bool = False,
    ) -> None:
        super().__init__()
        self.modulated = modulated
        self._alpha0 = layerscale_init  # residual-gate identity offset
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=not modulated)
        self.attn = SelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=not modulated)
        self.mlp = MLP(dim, int(dim * ffn_ratio))
        if not modulated:
            self.ls1 = LayerScale(dim, layerscale_init)
            self.ls2 = LayerScale(dim, layerscale_init)

    def forward(self, x: Tensor, rope: RoPE, mod: Tensor | None = None, key_mask: Tensor | None = None) -> Tensor:
        """``key_mask``: see ``SelfAttention.forward`` (standard block only)."""
        if not self.modulated:
            if key_mask is None:
                x = x + self.ls1(self.attn(self.norm1(x), rope))
            else:
                x = x + self.ls1(self.attn(self.norm1(x), rope, key_mask))
            return x + self.ls2(self.mlp(self.norm2(x)))
        assert key_mask is None, "a key mask is not implemented for modulated blocks"
        if mod is None:
            # Identity-at-init regime (raw == 0): gamma=1, beta=0, alpha=alpha0.
            x = x + self._alpha0 * self.attn(self.norm1(x), rope)
            return x + self._alpha0 * self.mlp(self.norm2(x))
        # mod: [n_tokens, 6*D] raw -> per-token (gamma, beta, alpha) per branch.
        g1, b1, a1, g2, b2, a2 = mod.chunk(6, dim=-1)  # each [n_tokens, D]
        h = self.norm1(x)
        x = x + (self._alpha0 + a1) * self.attn((1.0 + g1) * h + b1, rope)
        h = self.norm2(x)
        return x + (self._alpha0 + a2) * self.mlp((1.0 + g2) * h + b2)

    def forward_with_kv(self, x: Tensor, rope: RoPE) -> tuple[Tensor, Tensor, Tensor]:
        """Standard (unmodulated) block on ``x`` exactly as ``forward`` (the same ops), also
        returning the attention's k, v [B, H, N, D_h] (RoPE applied to k) for an isolated
        policy stream that reads them detached."""
        assert not self.modulated, "isolated policy tokens are not implemented for modulated blocks"
        B, N, D = x.shape
        q, k, v = self.attn._qkv(self.norm1(x), rope)
        a = self.attn._sdpa(q, k, v)
        x = x + self.ls1(self.attn.proj(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.ls2(self.mlp(self.norm2(x))), k, v

    def forward_with_readers(self, x: Tensor, rope: RoPE, readers: Tensor) -> tuple[Tensor, Tensor]:
        """Standard (unmodulated) block on ``x`` exactly as ``forward``, plus read-only tokens
        that use the same weights but attend one way (see SelfAttention.forward_with_readers)."""
        assert not self.modulated, "read-only policy tokens are not implemented for modulated blocks"
        a_x, a_r = self.attn.forward_with_readers(self.norm1(x), rope, self.norm1(readers))
        x = x + self.ls1(a_x)
        x = x + self.ls2(self.mlp(self.norm2(x)))
        r = readers + self.ls1(a_r)
        r = r + self.ls2(self.mlp(self.norm2(r)))
        return x, r


@torch.no_grad()
def qk_gain(block: "ViTBlock") -> float:
    """The largest attention logit a block can produce per pair of unit-norm LayerNorm outputs, max over heads:
    ``||A^T B||_2 / sqrt(head_dim)`` with ``A = W_q[h] diag(g)``, ``B = W_k[h] diag(g)`` and ``g`` the norm1 gain
    (1 for a modulated block). A real logit can be up to ``dim`` times larger (LayerNorm outputs have norm
    ``sqrt(dim)``) plus the q bias. Weights only, fp64 on CPU, ~ms. DINOv3 ViT-B/16's block 0: ~64; exp38 grew it to
    2.7e5 (step-442368) and its val collapsed past ~1e5 (canvit_claude/canvit/block0_logits/README.md)."""
    attn = block.attn
    W = attn.qkv.weight.detach().to("cpu", torch.float64)
    D = W.shape[1]
    g = torch.ones(D, dtype=torch.float64)
    if block.norm1.weight is not None:
        g = block.norm1.weight.detach().to("cpu", torch.float64)
    hd = attn.head_dim
    best = 0.0
    for h in range(attn.num_heads):
        A = W[h * hd:(h + 1) * hd] * g
        B = W[D + h * hd:D + (h + 1) * hd] * g
        lam = torch.linalg.eigvals((A @ A.T) @ (B @ B.T)).real.max().clamp_min(0)
        best = max(best, float(lam.sqrt()) * hd ** -0.5)
    return best


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------


class ViTBackbone(nn.Module):
    """ViT backbone: patch embedding + transformer blocks."""

    embed_dim: int
    num_heads: int
    n_blocks: int
    patch_size_px: int
    ffn_ratio: float
    rope_base: float
    layerscale_init: float
    modulated: bool

    def __init__(
        self,
        *,
        embed_dim: int,
        num_heads: int,
        n_blocks: int,
        patch_size: int,
        ffn_ratio: float,
        rope_base: float,
        layerscale_init: float,
        modulated: bool = False,
        patch_stride: int | None = None,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.n_blocks = n_blocks
        self.patch_size_px = patch_size
        # Patch-embed conv stride; defaults to patch_size (non-overlapping). A
        # smaller value makes the uniform patcher's patches overlap. Only the
        # uniform path uses patch_embed, so this is inert for foveated/square.
        self.patch_stride_px = patch_stride if patch_stride is not None else patch_size
        self.ffn_ratio = ffn_ratio
        self.rope_base = rope_base
        self.layerscale_init = layerscale_init
        self.modulated = modulated

        self.patch_embed = PatchEmbed(patch_size, embed_dim, stride=self.patch_stride_px)
        self.blocks = nn.ModuleList([
            ViTBlock(embed_dim, num_heads, ffn_ratio, layerscale_init, modulated=modulated)
            for _ in range(n_blocks)
        ])
        for i in MATH_SDPA_BLOCKS:
            if i < n_blocks:
                self.blocks[i].attn.math_sdpa = True
        self._init_weights()

    def _init_weights(self) -> None:
        """Match DINOv3 init: trunc_normal_(std=0.02) for Linear weights, zeros for biases."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, LayerScale):
                nn.init.constant_(module.gamma, self.layerscale_init)
            elif isinstance(module, PatchEmbed):
                proj = module.proj
                k = 1.0 / (proj.in_channels * proj.kernel_size[0] * proj.kernel_size[1])
                nn.init.uniform_(proj.weight, -math.sqrt(k), math.sqrt(k))
                if proj.bias is not None:
                    nn.init.uniform_(proj.bias, -math.sqrt(k), math.sqrt(k))

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads
