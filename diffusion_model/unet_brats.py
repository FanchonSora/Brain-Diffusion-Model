"""
Unified U-Net for Prompt-Guided Adaptive Cross-Attention Latent Diffusion.

This U-Net denoises a SINGLE target modality's latent, conditioned on:
  - timestep (sinusoidal embedding)
  - target_id (which modality to synthesize, via FiLM)
  - context (condition modality tokens, via AdaptiveCrossAttention)

Key differences from the old concatenation-based UNet:
  - in_channels = latent_channels (e.g. 4), NOT 36
  - Cross-attention replaces input concatenation for condition fusion
  - Target modality embedding is added to timestep embedding (FiLM)
  - AdaptiveCrossAttentionBlock in middle + output blocks
"""
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from .fp16_util import convert_module_to_f16, convert_module_to_f32
from .modules import (
    checkpoint,
    conv_nd,
    linear,
    zero_module,
    normalization,
    timestep_embedding,
    TimestepEmbedSequential,
    ResBlock,
    AttentionBlock,
    AdaptiveCrossAttentionBlock,
    AdaptiveMambaCrossAttentionBlock,
    Upsample,
    Downsample,
)

NUM_MODALITIES = 4

class UnifiedUNetModel(nn.Module):
    """
    Unified U-Net with Adaptive Cross-Attention for missing modality synthesis.

    Architecture overview:
      Input:  noisy target latent [B, latent_ch, D, H, W]
      Output: predicted noise [B, latent_ch, D, H, W]

    Conditioning:
      - target_id: integer modality ID → embedded → added to time_embed (FiLM)
      - context: [B, L, context_dim] tokens from condition modalities
      - context_mask: [B, L] boolean mask (True = valid token)

    The cross-attention is applied at the bottleneck (middle block) and at
    decoder levels matching `attention_resolutions`, keeping VRAM usage moderate.

    :param image_size: spatial resolution of the latent (e.g. 48).
    :param in_channels: channels in the input latent (e.g. 4 from AE).
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output (same as in_channels).
    :param num_res_blocks: number of residual blocks per level.
    :param attention_resolutions: downsample rates at which attention is applied.
    :param dropout: dropout probability.
    :param channel_mult: channel multiplier per level.
    :param conv_resample: if True, use learned convolutions for resampling.
    :param dims: 2D or 3D convolutions.
    :param num_modalities: number of distinct MRI modalities for target embedding.
    :param context_dim: feature dimension of context tokens for cross-attention.
    :param use_checkpoint: use gradient checkpointing.
    :param use_fp16: use float16 for the model torso.
    :param num_heads: number of attention heads.
    :param num_head_channels: channels per head (overrides num_heads).
    :param use_scale_shift_norm: use FiLM-like conditioning in ResBlocks.
    :param resblock_updown: use ResBlocks for up/downsampling.
    :param use_cross_attention_in_output: if True, add cross-attention in output blocks.
    :param use_gating: if True, enable Modality Importance Gating in cross-attention.
    """
    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=3,
        num_modalities=NUM_MODALITIES,
        context_dim=None,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_cross_attention_in_output=True,
        use_gating=True,
        use_mamba=False,
    ):
        super().__init__()
        if num_heads_upsample == -1:
            num_heads_upsample = num_heads
        if context_dim is None:
            context_dim = model_channels
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_modalities = num_modalities
        self.context_dim = context_dim
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.use_cross_attention_in_output = use_cross_attention_in_output
        self.use_mamba = use_mamba
        # Time embedding (sinusoidal → MLP)
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )
        # Target modality embedding (FiLM conditioning)
        # Embedded target_id is added to the time embedding so every
        # ResBlock knows which modality is being synthesized.
        self.target_modality_emb = nn.Embedding(num_modalities, time_embed_dim)
        nn.init.normal_(self.target_modality_emb.weight, mean=0.0, std=0.02)
        # Input blocks (encoder path)
        ch = input_ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))]
        )
        self._feature_size = ch
        input_block_chans = [ch]
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    # Self-attention only in encoder (no cross-attention)
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch
        # Middle block (bottleneck) — Self-Attention + Cross-Attention
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            # Self-attention for intra-feature spatial reasoning
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            # Cross-attention for condition fusion (CORE NOVELTY)
            AdaptiveMambaCrossAttentionBlock(
                channels=ch,
                context_dim=context_dim,
                num_modalities=num_modalities,
                use_checkpoint=use_checkpoint,
                use_gating=use_gating,
            ) if self.use_mamba else AdaptiveCrossAttentionBlock(
                channels=ch,
                context_dim=context_dim,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_checkpoint=use_checkpoint,
                num_modalities=num_modalities,
                use_gating=use_gating,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch
        # Output blocks (decoder path)
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    # Self-attention
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                    # Cross-attention in output blocks (condition fusion)
                    if use_cross_attention_in_output:
                        layers.append(
                            AdaptiveMambaCrossAttentionBlock(
                                channels=ch,
                                context_dim=context_dim,
                                num_modalities=num_modalities,
                                use_checkpoint=use_checkpoint,
                                use_gating=use_gating,
                            ) if self.use_mamba else AdaptiveCrossAttentionBlock(
                                channels=ch,
                                context_dim=context_dim,
                                num_heads=num_heads_upsample,
                                num_head_channels=num_head_channels,
                                use_checkpoint=use_checkpoint,
                                num_modalities=num_modalities,
                                use_gating=use_gating,
                            )
                        )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
        # Output projection
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, input_ch, out_channels, 3, padding=1)),
        )

    def convert_to_fp16(self):
        """Convert the torso of the model to float16."""
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """Convert the torso of the model to float32."""
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    def forward(self, x, timesteps, context=None, context_mask=None, target_id=None):
        """
        Apply the model to an input batch.

        :param x: [B, in_channels, D, H, W] — noisy target latent.
        :param timesteps: [B] — diffusion timestep indices.
        :param context: [B, L, context_dim] — condition tokens from available
                        modalities (flattened + prompt-embedded latents).
        :param context_mask: [B, L] bool — True for valid context tokens,
                             False for padding (from variable conditions).
        :param target_id: [B] long — which modality to synthesize (0-3).
        :return: [B, out_channels, D, H, W] — predicted noise.
        """
        # ---- Build conditioning embedding ----
        # Sinusoidal timestep embedding
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        # Add target modality embedding (FiLM conditioning)
        if target_id is not None:
            emb = emb + self.target_modality_emb(target_id)
        # ---- Encoder (input blocks) ----
        hs = []
        h = x.type(self.dtype)
        for module in self.input_blocks:
            h = module(h, emb, context=context, context_mask=context_mask)
            hs.append(h)
        # ---- Bottleneck (middle block) ----
        h = self.middle_block(h, emb, context=context, context_mask=context_mask)
        # ---- Decoder (output blocks) ----
        for module in self.output_blocks:
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb, context=context, context_mask=context_mask)
        h = h.type(x.dtype)
        return self.out(h)

def create_unified_model(
    image_size,
    num_channels,
    num_res_blocks,
    in_channels=4,
    out_channels=4,
    context_dim=None,
    channel_mult="",
    learn_sigma=False,
    use_checkpoint=False,
    attention_resolutions="16",
    num_heads=1,
    num_head_channels=-1,
    num_heads_upsample=-1,
    use_scale_shift_norm=False,
    dropout=0,
    resblock_updown=False,
    use_fp16=False,
    use_new_attention_order=False,
    num_modalities=NUM_MODALITIES,
    use_cross_attention_in_output=True,
    use_gating=True,
    use_mamba=False,
):
    if channel_mult == "":
        if image_size == 512:
            channel_mult = (0.5, 1, 1, 2, 2, 4, 4)
        elif image_size == 256:
            channel_mult = (1, 1, 2, 2, 4, 4)
        elif image_size == 192:
            channel_mult = (1, 1, 2, 3, 4)
        elif image_size == 64:
            channel_mult = (1, 2, 3, 4)
        elif image_size == 48:
            channel_mult = (1, 2, 4)
        elif image_size == 24:
            channel_mult = (1, 2)
        else:
            raise ValueError(f"unsupported image size: {image_size}")
    else:
        channel_mult = tuple(int(ch_mult) for ch_mult in channel_mult.split(","))
    attention_ds = []
    for res in attention_resolutions.split(","):
        attention_ds.append(image_size // int(res))
    return UnifiedUNetModel(
        image_size=image_size,
        in_channels=in_channels,
        model_channels=num_channels,
        out_channels=(2 * out_channels if learn_sigma else out_channels),
        num_res_blocks=num_res_blocks,
        attention_resolutions=tuple(attention_ds),
        dropout=dropout,
        channel_mult=channel_mult,
        num_modalities=num_modalities,
        context_dim=context_dim,
        use_checkpoint=use_checkpoint,
        use_fp16=use_fp16,
        num_heads=num_heads,
        num_head_channels=num_head_channels,
        num_heads_upsample=num_heads_upsample,
        use_scale_shift_norm=use_scale_shift_norm,
        resblock_updown=resblock_updown,
        use_new_attention_order=use_new_attention_order,
        use_cross_attention_in_output=use_cross_attention_in_output,
        use_gating=use_gating,
        use_mamba=use_mamba,
    )
