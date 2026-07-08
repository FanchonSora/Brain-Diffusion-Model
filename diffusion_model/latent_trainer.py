import torch
import torch.nn as nn
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
from diffusion_model.modules import ModalityEmbedding, conv_nd
import torch.nn.functional as F
from diffusion_model.trainer_brats import default, extract, noise_like
import numpy as np
from tqdm import tqdm

class LatentGaussianDiffusion(GaussianDiffusion):
    def __init__(self, denoise_fn, autoencoder, latent_size, latent_depth, scale_factor=1.0, shift_factor=0.0, context_proj_dim=None, *args, **kwargs):
        super().__init__(denoise_fn, *args, **kwargs)
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor
        self.shift_factor = shift_factor
        self.latent_size = latent_size
        self.latent_depth = latent_depth
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()
        latent_channels = self.autoencoder.latent_channels if hasattr(self.autoencoder, 'latent_channels') else 4
        self.modality_emb = ModalityEmbedding(num_modalities=4, embed_dim=latent_channels)
        self.context_pool_conv = nn.Sequential(
            conv_nd(3, latent_channels, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(min(32, latent_channels), latent_channels),
            nn.SiLU(),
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
        cond_volumes: [B, K, D, H, W]
        cond_ids: [B, K]
        cond_padding_mask: [B, K] boolean
        
        Returns:
            context: [B, K*h'*w'*d', C_proj] — flattened context tokens
            context_mask: [B, K*h'*w'*d'] — True for valid tokens
            num_active_conditions: K (int) — actual number of condition modalities
        """
        if cond_volumes is None or cond_volumes.shape[1] == 0:
            return None, None, 0           
        B, K, H, W, D = cond_volumes.shape
        with torch.no_grad():
            x_in = cond_volumes.view(B*K, 1, H, W, D)
            latent_c = self.encode(x_in)  # [B*K, C_lat, d, h, w]
        _, C_lat, h, w, d = latent_c.shape
        latent_c = latent_c.view(B, K, C_lat, h, w, d)
        safe_cond_ids = torch.clamp(cond_ids, min=0)
        latents_with_emb = []
        for k in range(K):
            latent_k = latent_c[:, k]
            latent_k_emb = self.modality_emb(latent_k, safe_cond_ids[:, k])
            latents_with_emb.append(latent_k_emb)
        latent_c = torch.stack(latents_with_emb, dim=1) # [B, K, C_lat, h, w, d]
        # Pools from 48×48×36 → 24×24×18 = 10,368 tokens per modality
        pooled = []
        for k in range(K):
            lk = latent_c[:, k]  # [B, C_lat, h, w, d]
            lk = self.context_pool_conv(lk)  # [B, C_lat, h', w', d']
            pooled.append(lk)
        latent_c = torch.stack(pooled, dim=1)
        _, _, h, w, d = latent_c[:, 0].shape 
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
        V-prediction loss (Salimans & Ho 2022, "Progressive Distillation").
        
        Instead of predicting noise (ε) or clean data (x₀) separately,
        the model predicts velocity: v = sqrt(α_t) * ε - sqrt(1-α_t) * x₀
        
        Benefits:
        - Single unified target that naturally handles all noise levels
        - No conflicting gradients between ε and x₀ objectives
        - Numerically stable (no division by near-zero sqrt(α))
        - Standard for cosine schedule (used by SD 2.x, SDXL)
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
        loss = F.mse_loss(v_pred, v_target)
        with torch.no_grad():
            eps_from_v = sqrt_alpha * v_pred + sqrt_one_minus_alpha * x_noisy
            x0_from_v = sqrt_alpha * x_noisy - sqrt_one_minus_alpha * v_pred
            self._last_loss_v = loss.detach().item()
            self._last_loss_eps = F.mse_loss(eps_from_v, noise).item()
            self._last_loss_x0 = F.mse_loss(x0_from_v, x_start).item()
        return loss

    def forward(self, target_volume, target_id, cond_volumes=None, cond_ids=None, cond_padding_mask=None, *args, **kwargs):
        with torch.no_grad():
            latent_x = self.encode(target_volume)
        b, c, h, w, d = latent_x.shape
        device = latent_x.device
        assert h == self.latent_size and w == self.latent_size and d == self.latent_depth, \
            f'latent spatial dims must be ({self.latent_size}, {self.latent_size}, {self.latent_depth}), got ({h}, {w}, {d})'
        context, context_mask, num_active_conds = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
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
            x_recon.clamp_(-1., 1.)
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def sample(self, batch_size=1, target_id=None, cond_volumes=None, cond_ids=None, cond_padding_mask=None):
        context, context_mask, _ = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        latent_shape = (batch_size, self.channels, self.latent_size, self.latent_size, self.latent_depth)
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
    def ddim_sample(self, batch_size=1, target_id=None, cond_volumes=None, cond_ids=None,
                    cond_padding_mask=None, ddim_steps=50, eta=0.0):
        """
        DDIM sampling with v-prediction.
        Converts v → (ε, x₀) at each step for the DDIM update rule.
        """
        context, context_mask, _ = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        latent_shape = (batch_size, self.channels, self.latent_size, self.latent_size, self.latent_depth)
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
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            eps_pred = sqrt_one_minus_alpha_t * img + sqrt_alpha_t * v_pred
            if i < len(ddim_timesteps) - 1:
                alpha_t_prev = alphas_cumprod[int(ddim_timesteps[i + 1])]
            else:
                alpha_t_prev = torch.tensor(1.0, device=device)
            # DDIM update using recovered ε and x₀
            sigma_sq = (1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev)
            sigma = eta * torch.sqrt(torch.clamp(sigma_sq, min=0.0))
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_t_prev - sigma**2, min=0)) * eps_pred
            noise = torch.randn_like(img) if (eta > 0 and i < len(ddim_timesteps) - 1) else 0
            
            img = torch.sqrt(alpha_t_prev) * x0_pred + dir_xt + sigma * noise
        # Decode latent to pixel space
        image_samples = self.decode(img)
        return image_samples
