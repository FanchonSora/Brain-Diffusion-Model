from abc import abstractmethod
import math
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None

def checkpoint(func, inputs, params, flag):
    if flag:
        args = tuple(inputs) + tuple(params)
        return CheckpointFunction.apply(func, len(inputs), *args)
    else:
        return func(*inputs)

class CheckpointFunction(th.autograd.Function):
    @staticmethod
    def forward(ctx, run_function, length, *args):
        ctx.run_function = run_function
        ctx.input_tensors = list(args[:length])
        ctx.input_params = list(args[length:])
        with th.no_grad():
            output_tensors = ctx.run_function(*ctx.input_tensors)
        return output_tensors
    @staticmethod
    def backward(ctx, *output_grads):
        ctx.input_tensors = [x.detach().requires_grad_(True) for x in ctx.input_tensors]
        with th.enable_grad():
            # Fixes a bug where the first op in run_function modifies the
            # Tensor storage in place, which is not allowed for detach()'d
            # Tensors.
            shallow_copies = [x.view_as(x) for x in ctx.input_tensors]
            output_tensors = ctx.run_function(*shallow_copies)
        input_grads = th.autograd.grad(
            output_tensors,
            ctx.input_tensors + ctx.input_params,
            output_grads,
            allow_unused=True,
        )
        del ctx.input_tensors
        del ctx.input_params
        del output_tensors
        return (None, None) + input_grads

def conv_nd(dims, *args, **kwargs):
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")

def linear(*args, **kwargs):
    return nn.Linear(*args, **kwargs)

def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module

def scale_module(module, scale):
    for p in module.parameters():
        p.detach().mul_(scale)
    return module

def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))

def normalization(channels):
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")
    num_groups = min(32, channels)
    while num_groups > 1 and channels % num_groups != 0:
        num_groups -= 1
    return GroupNorm32(num_groups, channels)

def timestep_embedding(timesteps, dim, max_period=1000):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = th.exp(
        -math.log(max_period) * th.arange(start=0, end=half, dtype=th.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)
    if dim % 2:
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

class SiLU(nn.Module):
    def forward(self, x):
        return x * th.sigmoid(x)

class GroupNorm32(nn.GroupNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)

class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """
    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads_channels: int,
        output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            th.randn(embed_dim, spacial_dim ** 2 + 1) / embed_dim ** 0.5
        )
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = th.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]

class TimestepBlock(nn.Module):
    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """

class CrossAttentionEnabled(nn.Module):
    """
    Marker base class for modules that accept cross-attention context.
    Subclasses must implement forward(x, emb, context, context_mask).
    """
    @abstractmethod
    def forward(self, x, emb, context=None, context_mask=None):
        """
        :param x: feature tensor [B, C, ...]
        :param emb: timestep embedding [B, emb_dim]
        :param context: cross-attention context [B, L, C_ctx]
        :param context_mask: boolean mask [B, L], True = valid token
        """

class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input. Also supports passing cross-attention context
    to CrossAttentionEnabled layers.
    """
    def forward(self, x, emb, context=None, context_mask=None):
        for layer in self:
            if isinstance(layer, CrossAttentionEnabled):
                x = layer(x, emb, context=context, context_mask=context_mask)
            elif isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x

class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """
    def __init__(self, channels, use_conv, dims=3, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2] * 2, x.shape[3] * 2, x.shape[4] * 2), mode="trilinear"
            )
        elif self.dims == 2:
            x = F.interpolate(x, scale_factor=2, mode="bilinear")
        else:
            x = F.interpolate(x, scale_factor=2, mode="trilinear")
        if self.use_conv:
            x = self.conv(x)
        return x

class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.
    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """
    def __init__(self, channels, use_conv, dims=3, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (2, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)

class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=3,
        use_checkpoint=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.
        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h

class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.
    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """
    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)
        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(), True)

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)

def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    matmul_ops = 2 * b * (num_spatial ** 2) * c
    model.total_ops += th.DoubleTensor([matmul_ops])

class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)
    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)

class QKVAttention(nn.Module):
    """
    A module which performs QKV attention and splits in a different order.
    """
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        """
        Apply QKV attention.
        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)
    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)

# Modules for Prompt-Guided Adaptive Cross-Attention Architecture

class ModalityEmbedding(nn.Module):
    """
    Learnable modality prompt embeddings.
    Maps each modality ID (0=T1, 1=T1ce, 2=T2, 3=FLAIR) to a feature vector,
    then broadcasts it spatially and adds it to the corresponding latent map.
    This acts as a "modality tag" so the network can distinguish which MRI
    sequence a latent representation came from.
    Usage:
        mod_emb = ModalityEmbedding(num_modalities=4, embed_dim=4)
        # latent: [B, C, D, H, W],  modality_id: [B] (long)
        tagged_latent = mod_emb(latent, modality_id)
    """
    def __init__(self, num_modalities: int = 4, embed_dim: int = 4):
        """
        :param num_modalities: Number of distinct modalities (default: 4 for BraTS).
        :param embed_dim: Dimension of the embedding vector. Must match the
                          channel dimension of the latent maps it will be added to.
        """
        super().__init__()
        self.num_modalities = num_modalities
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(num_modalities, embed_dim)

        # Initialize embeddings with small values for stable training
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, latent, modality_id):
        """
        Add modality embedding to a latent map.
        :param latent: [B, C, D, H, W] or [B, C, H, W] — the latent features.
        :param modality_id: [B] (long) — modality index for each sample.
        :return: latent + broadcast(embedding), same shape as input.
        """
        # [B] → [B, embed_dim]
        emb = self.embedding(modality_id)
        # Broadcast to spatial dimensions:
        # [B, C] → [B, C, 1, 1, 1] (3D) or [B, C, 1, 1] (2D)
        n_spatial = latent.ndim - 2  # number of spatial dims
        for _ in range(n_spatial):
            emb = emb.unsqueeze(-1)
        return latent + emb

    def embed_tokens(self, modality_ids):
        """
        Get raw embedding vectors without broadcasting (for building context).
        :param modality_ids: [B, K] or [K] — modality indices.
        :return: [B, K, embed_dim] or [K, embed_dim]
        """
        return self.embedding(modality_ids)

class AdaptiveCrossAttentionBlock(CrossAttentionEnabled):
    """
    Adaptive Cross-Attention block for fusing condition modality features
    into the target modality's denoising path.
    Key innovations:
    1. Cross-attention: Query from target features, Key/Value from condition tokens.
    2. Modality Importance Gating: A small MLP predicts per-modality weights
       from the query features, allowing the model to adaptively focus on
       the most relevant condition modalities for each spatial region.
    3. Uses PyTorch's scaled_dot_product_attention which auto-selects the
       most efficient backend (FlashAttention v2 / memory-efficient / math).
    Architecture:
        Input x [B, C, D, H, W] → flatten → Q projection
        Context [B, L, C_ctx] → KV projection
        → Multi-head Cross-Attention (with optional gating)
        → Output projection (zero-initialized)
        → Residual connection → reshape back to [B, C, D, H, W]
    :param channels: Number of feature channels (C) in the target features.
    :param context_dim: Dimension of context token features (C_ctx).
                        If None, defaults to channels.
    :param num_heads: Number of attention heads.
    :param num_head_channels: Channels per head (overrides num_heads if > 0).
    :param use_checkpoint: If True, use gradient checkpointing.
    :param num_modalities: Number of distinct condition modalities for gating.
    :param use_gating: If True, enable Modality Importance Gating (novelty).
    """
    def __init__(
        self,
        channels,
        context_dim=None,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        num_modalities=4,
        use_gating=True,
    ):
        super().__init__()
        self.channels = channels
        self.context_dim = context_dim or channels
        self.use_checkpoint = use_checkpoint
        self.use_gating = use_gating
        self.num_modalities = num_modalities
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert channels % num_head_channels == 0, \
                f"channels {channels} not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.head_dim = channels // self.num_heads
        # Normalization
        self.norm_q = normalization(channels)
        self.norm_kv = nn.LayerNorm(self.context_dim)
        # Projections
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(self.context_dim, channels)
        self.to_v = nn.Linear(self.context_dim, channels)
        # Output projection (zero-initialized for residual stability)
        self.proj_out = zero_module(nn.Linear(channels, channels))
        # --- Modality Importance Gating (the novelty component) ---
        if self.use_gating:
            self.gate_mlp = nn.Sequential(
                nn.Linear(channels, channels // 4),
                nn.SiLU(),
                nn.Linear(channels // 4, num_modalities),
            )

    def forward(self, x, emb=None, context=None, context_mask=None):
        """
        :param x: [B, C, D, H, W] — target features
        :param emb: unused (kept for interface compatibility with TimestepBlock)
        :param context: [B, L, C_ctx] — condition tokens (from all available modalities)
        :param context_mask: [B, L] bool — True for valid context tokens
        :return: [B, C, D, H, W]
        """
        return checkpoint(
            self._forward,
            (x, context, context_mask),
            self.parameters(),
            self.use_checkpoint,
        )

    def _forward(self, x, context, context_mask):
        b, c, *spatial = x.shape
        spatial_len = 1
        for s in spatial:
            spatial_len *= s
        if context is None:
            return x
        # ---- Query: from target features ----
        # [B, C, D, H, W] → [B, C, L_q] → [B, L_q, C]
        x_flat = x.reshape(b, c, spatial_len)
        q = self.norm_q(x_flat).permute(0, 2, 1)  # [B, L_q, C]
        q = self.to_q(q)  # [B, L_q, C]
        # ---- Key & Value: from context ----
        # context: [B, L_kv, C_ctx]
        ctx_normed = self.norm_kv(context)
        k = self.to_k(ctx_normed)  # [B, L_kv, C]
        v = self.to_v(ctx_normed)  # [B, L_kv, C]
        # ---- Modality Importance Gating ----
        if self.use_gating and hasattr(self, 'gate_mlp'):
            L_kv = v.shape[1]
            
            # Compute gating weights for ALL possible modalities
            q_pooled = q.mean(dim=1)  # [B, C]
            gate_logits = self.gate_mlp(q_pooled) 
            if context_mask is not None:
                valid_counts = context_mask.float().sum(dim=1)  # [B]
                K_actual = max(1, int(valid_counts.max().item() / max(1, L_kv)) * self.num_modalities)
                K_inferred = self.num_modalities  # default
                for k_try in range(1, self.num_modalities + 1):
                    if L_kv % k_try == 0:
                        tokens_per = L_kv // k_try
                        # Check if first tokens_per are all True and pattern repeats
                        if context_mask.shape[1] >= tokens_per:
                            first_valid = context_mask[0, :tokens_per].all().item()
                            if first_valid:
                                K_inferred = k_try
                # Use K_inferred for splitting
                K_actual = K_inferred
            else:
                K_actual = self.num_modalities
            
            tokens_per_mod = L_kv // max(K_actual, 1)
            
            # Only use gate weights for the K active modalities
            # Select first K gate logits and apply softmax only over those
            gate_active = gate_logits[:, :K_actual]  # [B, K_actual]
            gate_weights = th.softmax(gate_active, dim=-1)  # [B, K_actual]
            
            # Store for logging/visualization
            self._last_gate_weights = gate_weights.detach()

            # Build per-token weight vector: [B, L_kv, 1]
            token_weight_parts = []
            for m in range(K_actual):
                w = gate_weights[:, m:m+1]  # [B, 1]
                # Scale by K_actual so softmax weights (avg ~1/K) don't shrink signal
                w = (w * K_actual).unsqueeze(1).expand(b, tokens_per_mod, 1)
                token_weight_parts.append(w)
            token_weights = th.cat(token_weight_parts, dim=1)  # [B, K_actual*tokens_per_mod, 1]

            # Handle remainder tokens if L_kv not evenly divisible
            assigned = tokens_per_mod * K_actual
            if assigned < L_kv:
                remainder = L_kv - assigned
                last_w = gate_weights[:, -1:] * K_actual
                last_w = last_w.unsqueeze(1).expand(b, remainder, 1)
                token_weights = th.cat([token_weights, last_w], dim=1)

            # Weight value tokens per-modality
            v = v * token_weights  # [B, L_kv, C]

        # ---- Reshape for multi-head attention ----
        # [B, L, C] → [B, num_heads, L, head_dim]
        q = q.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        # ---- Build attention mask ----
        attn_mask = None
        if context_mask is not None:
            # context_mask: [B, L_kv] bool, True = valid
            # scaled_dot_product_attention expects True to indicate a masked-out position.
            attn_mask = (~context_mask[:, None, None, :]).bool()  # [B, 1, 1, L_kv]
        # ---- Scaled Dot-Product Attention ----
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=0.0,
        )  # [B, num_heads, L_q, head_dim]
        # ---- Reshape back ----
        # [B, num_heads, L_q, head_dim] → [B, L_q, C]
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, spatial_len, c)
        # ---- Output projection + residual ----
        out = self.proj_out(attn_out)  # [B, L_q, C]
        out = out.permute(0, 2, 1).reshape(b, c, *spatial)  # [B, C, D, H, W]
        return x + out

class AdaptiveMambaCrossAttentionBlock(CrossAttentionEnabled):
    """
    Novelty: Replaces standard multi-head cross-attention with a Vision Mamba (VSSM) block.
    This provides O(N) complexity with global receptive field, perfect for 3D latent conditioning.
    """
    def __init__(
        self,
        channels,
        context_dim,
        num_modalities=4,
        use_checkpoint=True,
        use_gating=False
    ):
        super().__init__()
        self.channels = channels
        self.context_dim = context_dim
        self.use_checkpoint = use_checkpoint
        self.use_gating = use_gating
        self.norm_q = normalization(channels)
        self.norm_kv = nn.LayerNorm(context_dim)
        self.to_kv = nn.Linear(context_dim, channels)
        if Mamba is not None:
            self.mamba = Mamba(
                d_model=channels,
                d_state=16,
                d_conv=4,
                expand=2,
            )
        else:
            self.mamba = nn.Identity()
        self.proj_out = zero_module(nn.Linear(channels, channels))
        if self.use_gating:
            self.gate_mlp = nn.Sequential(
                nn.Linear(channels, channels // 4),
                nn.SiLU(),
                nn.Linear(channels // 4, num_modalities),
            )
        
    def forward(self, x, emb=None, context=None, context_mask=None):
        return checkpoint(
            self._forward, 
            (x, context, context_mask), 
            self.parameters(), 
            self.use_checkpoint
        )
        
    def _forward(self, x, context, context_mask):
        b, c, *spatial = x.shape
        spatial_len = 1
        for s in spatial: spatial_len *= s
        
        if context is None or Mamba is None:
            return x
            
        x_flat = x.reshape(b, c, spatial_len)
        q = self.norm_q(x_flat).permute(0, 2, 1) # [B, L_q, C]
        
        ctx_normed = self.norm_kv(context)
        kv = self.to_kv(ctx_normed) # [B, L_kv, C]
        
        # Cross-Attention via sequence concatenation
        concat_seq = th.cat([kv, q], dim=1) # [B, L_kv + L_q, C]
        
        # Mamba forward (O(N) global mixing)
        out_seq = self.mamba(concat_seq)
        
        # Extract q part
        L_kv = kv.shape[1]
        out_q = out_seq[:, L_kv:, :] # [B, L_q, C]
        
        if self.use_gating and hasattr(self, 'gate_mlp'):
            q_pooled = q.mean(dim=1)
            gate_logits = self.gate_mlp(q_pooled)
            gate_scale = th.sigmoid(gate_logits)
            gate_scale = gate_scale.mean(dim=-1, keepdim=True).unsqueeze(1)
            out_q = out_q * (gate_scale * 2.0)
            
        out = self.proj_out(out_q)
        out = out.permute(0, 2, 1).reshape(b, c, *spatial)
        
        return x + out
