import torch
import torch.nn as nn
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
from diffusion_model.modules import ModalityEmbedding, conv_nd
import torch.nn.functional as F
from diffusion_model.trainer_brats import default, extract, noise_like
import numpy as np
from tqdm import tqdm

class LatentGaussianDiffusion(GaussianDiffusion):
    def __init__(self, denoise_fn, autoencoder, latent_size, latent_depth, scale_factor=1.0, shift_factor=0.0, context_proj_dim=None, snr_gamma=5.0, timestep_sampler='logit_normal', timestep_mean=0.0, timestep_std=1.0, *args, **kwargs):
        super().__init__(denoise_fn, *args, **kwargs)
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor
        self.shift_factor = shift_factor
        self.latent_size = latent_size
        self.latent_depth = latent_depth
        self.snr_gamma = snr_gamma
        self.timestep_sampler = timestep_sampler
        self.timestep_mean = timestep_mean
        self.timestep_std = timestep_std
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()
        latent_channels = self.autoencoder.latent_channels if hasattr(self.autoencoder, 'latent_channels') else 4
        self.modality_emb = ModalityEmbedding(num_modalities=4, embed_dim=latent_channels)
        self.context_pool = nn.Sequential(
            conv_nd(3, latent_channels, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(32, latent_channels), latent_channels),
            nn.SiLU(),
            conv_nd(3, latent_channels, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(32, latent_channels), latent_channels),
            nn.SiLU(),
            nn.AdaptiveAvgPool3d((8, 8, 8)),  # Fixed output: 512 tokens per modality
        )
        if context_proj_dim is not None and context_proj_dim != latent_channels:
            self.context_proj = nn.Sequential(
                nn.Linear(latent_channels, context_proj_dim),
                nn.SiLU(),
                nn.Linear(context_proj_dim, context_proj_dim),
            )
        else:
            self.context_proj = None

    @torch.no_grad()
    def encode(self, x):
        """
        Encode input images to latent space.
        x: [B, 1, D, H, W]
        """
        self.autoencoder.eval()
        if hasattr(self.autoencoder, 'encode_stage_2_inputs'):
            latent = (self.autoencoder.encode_stage_2_inputs(x) - self.shift_factor) * self.scale_factor
        else:
            z_mu, z_sigma = self.autoencoder.encode(x)
            latent = (z_mu - self.shift_factor) * self.scale_factor
        return latent

    @torch.no_grad()
    def decode(self, latent):
        """
        Decode latent vectors back to image space.
        latent: [B, latent_channels, D, H, W]
        """
        self.autoencoder.eval()
        latent = (latent / self.scale_factor) + self.shift_factor
        
        if hasattr(self.autoencoder, 'decode_stage_2_outputs'):
            recon = self.autoencoder.decode_stage_2_outputs(latent)
        else:
            recon = self.autoencoder.decode(latent)
            
        return recon

    def _prepare_context(self, cond_volumes, cond_ids, cond_padding_mask):
        """
        Prepare context tokens and mask for cross-attention.
        cond_volumes: [B, K, D, H, W] — pixel-space condition volumes
        cond_ids: [B, K]
        cond_padding_mask: [B, K] boolean
        
        Returns:
            context: [B, K*h'*w'*d', C_proj] — flattened context tokens
            context_mask: [B, K*h'*w'*d'] — True for valid tokens
            num_active_conditions: K (int) — actual number of condition modalities
        """
        if cond_volumes is None or cond_volumes.shape[1] == 0:
            return None, None, 0
        B, K, D, H, W = cond_volumes.shape
        with torch.no_grad():
            x_in = cond_volumes.unsqueeze(2).reshape(B * K, 1, D, H, W)
            latent_c = self.encode(x_in)  # [B*K, C_lat, d, h, w]
        _, C_lat, h, w, d = latent_c.shape
        latent_c = latent_c.view(B, K, C_lat, h, w, d)
        return self._context_from_latent(latent_c, cond_ids, cond_padding_mask)

    def _prepare_context_from_latents(self, cond_latents, cond_ids, cond_padding_mask):
        """
        Prepare context from PRE-COMPUTED latent tensors (skip AE encoding).
        cond_latents: [B, K, C_lat, D', H', W'] — already encoded + scaled latents
        cond_ids: [B, K]
        cond_padding_mask: [B, K] boolean
        
        Returns: same as _prepare_context
        """
        if cond_latents is None or cond_latents.shape[1] == 0:
            return None, None, 0
        # cond_latents is already [B, K, C_lat, D', H', W']
        return self._context_from_latent(cond_latents, cond_ids, cond_padding_mask)

    def _context_from_latent(self, latent_c, cond_ids, cond_padding_mask):
        """
        Shared logic: apply modality embedding, pooling, projection to latent conditions.
        latent_c: [B, K, C_lat, d, h, w] — latent-space condition features
        cond_ids: [B, K]
        cond_padding_mask: [B, K]
        """
        B, K, C_lat = latent_c.shape[:3]
        safe_cond_ids = torch.clamp(cond_ids, min=0)
        latents_with_emb = []
        for k in range(K):
            latent_k = latent_c[:, k]
            latent_k_emb = self.modality_emb(latent_k, safe_cond_ids[:, k])
            latents_with_emb.append(latent_k_emb)
        latent_c = torch.stack(latents_with_emb, dim=1) # [B, K, C_lat, h, w, d]
        # Aggressive pooling: 48×48×36 → 8×8×8 = 512 tokens per modality
        pooled = []
        for k in range(K):
            lk = latent_c[:, k]  # [B, C_lat, h, w, d]
            lk = self.context_pool(lk)  # [B, C_lat, 8, 8, 8]
            pooled.append(lk)
        latent_c = torch.stack(pooled, dim=1)
        _, _, h, w, d = latent_c[:, 0].shape  # h=w=d=8
        # [B, K, C_lat, h, w, d] -> [B, K*h*w*d, C_lat]
        latent_c_flat = latent_c.view(B, K, C_lat, -1).transpose(2, 3).contiguous()
        latent_c_flat = latent_c_flat.view(B, K * h * w * d, C_lat)
        if self.context_proj is not None:
            latent_c_flat = self.context_proj(latent_c_flat)
        mask_expanded = cond_padding_mask.unsqueeze(-1).expand(B, K, h * w * d)
        context_mask = mask_expanded.reshape(B, K * h * w * d)
        return latent_c_flat, context_mask, K

    def p_losses(self, x_start, t, context=None, context_mask=None, target_id=None, noise=None):
        """
        V-prediction loss with Min-SNR-γ weighting.
        
        V-prediction (Salimans & Ho 2022, "Progressive Distillation"):
        The model predicts velocity: v = sqrt(α_t) * ε - sqrt(1-α_t) * x₀
        
        Min-SNR-γ weighting (Hang et al., ICCV 2023):
        Reweights loss per-timestep to eliminate conflicting gradients between
        high-SNR (easy) and low-SNR (hard) timesteps. For v-prediction:
            weight_t = min(SNR(t), γ) / (SNR(t) + 1)
        This achieves up to 3.4× faster convergence.
        """
        b, c, d, h, w = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        # Model predicts velocity v
        v_pred = self.denoise_fn(x_noisy, t, context=context,
                                  context_mask=context_mask, target_id=target_id)
        # Compute v-prediction target: v = sqrt(α_t) * ε - sqrt(1-α_t) * x₀
        alphas_cumprod = self.alphas_cumprod.to(t.device)[t]
        sqrt_alpha = torch.sqrt(alphas_cumprod).view(-1, 1, 1, 1, 1)
        sqrt_one_minus_alpha = torch.sqrt(1 - alphas_cumprod).view(-1, 1, 1, 1, 1)
        v_target = sqrt_alpha * noise - sqrt_one_minus_alpha * x_start
        # Per-sample MSE (reduce over spatial dims, keep batch dim)
        per_sample_loss = F.mse_loss(v_pred, v_target, reduction='none').mean(dim=[1, 2, 3, 4])  # [B]
        # Min-SNR-γ weighting (Hang et al., ICCV 2023)
        if self.snr_gamma > 0:
            # SNR(t) = α_t / (1 - α_t), clamped to avoid div-by-zero at t=T
            snr = alphas_cumprod / (1.0 - alphas_cumprod + 1e-8)  # [B]
            # For v-prediction: weight = min(SNR, γ) / (SNR + 1)
            clamped_snr = torch.clamp(snr, max=self.snr_gamma)
            min_snr_weight = clamped_snr / (snr + 1.0)  # [B]
            loss = (min_snr_weight * per_sample_loss).mean()
        else:
            loss = per_sample_loss.mean()
        with torch.no_grad():
            eps_from_v = sqrt_alpha * v_pred + sqrt_one_minus_alpha * x_noisy
            x0_from_v = sqrt_alpha * x_noisy - sqrt_one_minus_alpha * v_pred
            self._last_loss_v = loss.detach().item()
            self._last_loss_eps = F.mse_loss(eps_from_v, noise).item()
            self._last_loss_x0 = F.mse_loss(x0_from_v, x_start).item()
            if self.snr_gamma > 0:
                self._last_snr_weight_mean = min_snr_weight.mean().item()
        return loss

    def _sample_timesteps(self, batch_size, device):
        """
        Sample timesteps using logit-normal distribution (Esser et al., SD3 2024).
        
        Instead of uniform sampling, this concentrates samples near the critical
        transition zone (log SNR ≈ 0) where the model needs to learn the most.
        This avoids wasting compute on trivially easy timesteps.
        
        Fallback to uniform sampling if timestep_sampler != 'logit_normal'.
        """
        if self.timestep_sampler == 'logit_normal':
            # Sample from N(mean, std), then sigmoid to get u ∈ (0, 1)
            u = torch.randn(batch_size, device=device) * self.timestep_std + self.timestep_mean
            u = torch.sigmoid(u)  # map to (0, 1)
            t = (u * self.num_timesteps).long().clamp(0, self.num_timesteps - 1)
        else:
            t = torch.randint(0, self.num_timesteps, (batch_size,), device=device).long()
        return t

    def forward(self, target_volume, target_id, cond_volumes=None, cond_ids=None, cond_padding_mask=None, *args, **kwargs):
        with torch.no_grad():
            latent_x = self.encode(target_volume)
        b, c, d_lat, h_lat, w_lat = latent_x.shape
        device = latent_x.device
        assert d_lat == self.latent_depth and h_lat == self.latent_size and w_lat == self.latent_size, \
            f'latent spatial dims must be ({self.latent_depth}, {self.latent_size}, {self.latent_size}), got ({d_lat}, {h_lat}, {w_lat})'
        context, context_mask, num_active_conds = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        t = self._sample_timesteps(b, device)
        return self.p_losses(latent_x, t, context=context, context_mask=context_mask, target_id=target_id, *args, **kwargs)

    def forward_precomputed(self, target_latent, target_id, cond_latents=None, cond_ids=None, cond_padding_mask=None, *args, **kwargs):
        """
        Forward pass using pre-computed latents (skip AE encoding entirely).
        
        Args:
            target_latent: [B, C, D', H', W'] — already encoded + scaled target
            target_id: [B] — target modality ID
            cond_latents: [B, K, C, D', H', W'] — already encoded + scaled conditions
            cond_ids: [B, K] — condition modality IDs
            cond_padding_mask: [B, K] — True for valid conditions
        """
        latent_x = target_latent  # Already in latent space
        b, c, d_lat, h_lat, w_lat = latent_x.shape
        device = latent_x.device
        assert d_lat == self.latent_depth and h_lat == self.latent_size and w_lat == self.latent_size, \
            f'latent spatial dims must be ({self.latent_depth}, {self.latent_size}, {self.latent_size}), got ({d_lat}, {h_lat}, {w_lat})'
        context, context_mask, num_active_conds = self._prepare_context_from_latents(cond_latents, cond_ids, cond_padding_mask)
        t = self._sample_timesteps(b, device)
        return self.p_losses(latent_x, t, context=context, context_mask=context_mask, target_id=target_id, *args, **kwargs)

    def _v_to_eps_x0(self, x_t, t, v_pred):
        """Convert v-prediction to epsilon and x₀ predictions."""
        alphas_cumprod = self.alphas_cumprod.to(t.device)
        sqrt_alpha = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        x0_pred = sqrt_alpha * x_t - sqrt_one_minus_alpha * v_pred
        eps_pred = sqrt_one_minus_alpha * x_t + sqrt_alpha * v_pred
        return eps_pred, x0_pred

    def p_mean_variance(self, x, t, context=None, context_mask=None, target_id=None, clip_denoised=True):
        v_pred = self.denoise_fn(x, t, context=context, context_mask=context_mask, target_id=target_id)
        _, x_recon = self._v_to_eps_x0(x, t, v_pred)
        if clip_denoised:
            pass
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def sample(self, batch_size=1, target_id=None, cond_volumes=None, cond_ids=None, cond_padding_mask=None):
        context, context_mask, _ = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        latent_shape = (batch_size, self.channels, self.latent_depth, self.latent_size, self.latent_size)
        device = self.betas.device
        b = batch_size
        img = torch.randn(latent_shape, device=device)
        from tqdm import tqdm
        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            # predict
            model_mean, _, model_log_variance = self.p_mean_variance(
                x=img, t=t, context=context, context_mask=context_mask, target_id=target_id, clip_denoised=True
            )
            noise = noise_like(img.shape, device, False)
            nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(img.shape) - 1)))
            img = model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
        # Decode latent
        image_samples = self.decode(img)
        return image_samples

    @torch.no_grad()
    def ddim_sample(self, batch_size=1, target_id=None, cond_volumes=None, cond_latents=None, cond_ids=None,
                    cond_padding_mask=None, ddim_steps=50, eta=0.0):
        """
        DDIM sampling with v-prediction.
        Converts v → (ε, x₀) at each step for the DDIM update rule.
        """
        if cond_latents is not None:
            context, context_mask, _ = self._prepare_context_from_latents(cond_latents, cond_ids, cond_padding_mask)
        else:
            context, context_mask, _ = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        latent_shape = (batch_size, self.channels, self.latent_depth, self.latent_size, self.latent_size)
        device = self.betas.device
        # Create DDIM timestep subsequence (evenly spaced, descending)
        ddim_timesteps = np.linspace(0, self.num_timesteps - 1, ddim_steps, dtype=np.int64)
        ddim_timesteps = np.flip(ddim_timesteps).copy()
        alphas_cumprod = self.alphas_cumprod
        img = torch.randn(latent_shape, device=device)
        for i in tqdm(range(len(ddim_timesteps)), desc='DDIM sampling'):
            t_idx = int(ddim_timesteps[i])
            t_batch = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)
            # Model predicts velocity v
            v_pred = self.denoise_fn(img, t_batch, context=context,
                                     context_mask=context_mask, target_id=target_id)

            # Convert v-prediction to ε and x₀
            alpha_t = alphas_cumprod[t_idx]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
            x0_pred = sqrt_alpha_t * img - sqrt_one_minus_alpha_t * v_pred
            eps_pred = sqrt_one_minus_alpha_t * img + sqrt_alpha_t * v_pred
            if i < len(ddim_timesteps) - 1:
                alpha_t_prev = alphas_cumprod[int(ddim_timesteps[i + 1])]
            else:
                alpha_t_prev = torch.tensor(1.0, device=device)
            # DDIM update using recovered ε and x₀
            denom = torch.clamp(1 - alpha_t, min=1e-12)
            sigma_sq = (1 - alpha_t_prev) / denom * (1 - alpha_t / alpha_t_prev)
            sigma = eta * torch.sqrt(torch.clamp(sigma_sq, min=0.0))
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_t_prev - sigma**2, min=0.0)) * eps_pred
            noise = torch.randn_like(img) if (eta > 0 and i < len(ddim_timesteps) - 1) else 0
            
            img = torch.sqrt(alpha_t_prev) * x0_pred + dir_xt + sigma * noise
        # Decode latent to pixel space
        image_samples = self.decode(img)
        return image_samples
