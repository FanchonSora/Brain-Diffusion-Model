import torch
import torch.nn as nn
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
from diffusion_model.modules import ModalityEmbedding
import torch.nn.functional as F
from diffusion_model.trainer_brats import default, extract, noise_like

class LatentGaussianDiffusion(GaussianDiffusion):
    def __init__(self, denoise_fn, autoencoder, latent_size, latent_depth, scale_factor=1.0, shift_factor=0.0, context_proj_dim=None, *args, **kwargs):
        super().__init__(denoise_fn, *args, **kwargs)
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor
        self.shift_factor = shift_factor
        self.latent_size = latent_size
        self.latent_depth = latent_depth
    
        # Freeze autoencoder
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()
        
        latent_channels = self.autoencoder.latent_channels if hasattr(self.autoencoder, 'latent_channels') else 4
        # Add modality embedding for condition tokens
        self.modality_emb = ModalityEmbedding(num_modalities=4, embed_dim=latent_channels)
        
        # Context projection: project latent tokens to higher dimension for richer cross-attention
        # Without this, context_dim=4 is far too small for meaningful attention patterns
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
        """
        if cond_volumes is None or cond_volumes.shape[1] == 0:
            return None, None
            
        B, K, H, W, D = cond_volumes.shape
        
        # Encode conditions under no_grad
        with torch.no_grad():
            x_in = cond_volumes.view(B*K, 1, H, W, D)
            latent_c = self.encode(x_in)  # [B*K, C_lat, d, h, w]
            
        _, C_lat, h, w, d = latent_c.shape
        latent_c = latent_c.view(B, K, C_lat, h, w, d)
        
        # Replace -1 in cond_ids with 0 to prevent embedding out-of-bounds
        safe_cond_ids = torch.clamp(cond_ids, min=0)
        
        latents_with_emb = []
        for k in range(K):
            latent_k = latent_c[:, k]
            # Add embedding (requires_grad = True because modality_emb is learned)
            latent_k_emb = self.modality_emb(latent_k, safe_cond_ids[:, k])
            latents_with_emb.append(latent_k_emb)
            
        latent_c = torch.stack(latents_with_emb, dim=1) # [B, K, C_lat, h, w, d]
        
        # Spatial pooling to reduce context token count
        # Full resolution (48x48x36 = 82K tokens/modality) causes OOM with multi-head attention
        # Pool to 1/4 resolution (12x12x9 = 1296 tokens/modality) matching bottleneck size
        pool_h, pool_w, pool_d = max(h // 4, 1), max(w // 4, 1), max(d // 4, 1)
        pooled = []
        for k in range(K):
            lk = latent_c[:, k]  # [B, C_lat, h, w, d]
            lk = F.adaptive_avg_pool3d(lk, (pool_h, pool_w, pool_d))
            pooled.append(lk)
        latent_c = torch.stack(pooled, dim=1)
        h, w, d = pool_h, pool_w, pool_d
        
        # Flatten to tokens
        # [B, K, C_lat, h, w, d] -> [B, K*h*w*d, C_lat]
        latent_c_flat = latent_c.view(B, K, C_lat, -1).transpose(2, 3).contiguous()
        latent_c_flat = latent_c_flat.view(B, K * h * w * d, C_lat)
        
        # Project context tokens to higher dimension for richer cross-attention
        if self.context_proj is not None:
            latent_c_flat = self.context_proj(latent_c_flat)
        
        # Prepare context_mask
        mask_expanded = cond_padding_mask.unsqueeze(-1).expand(B, K, h * w * d)
        context_mask = mask_expanded.reshape(B, K * h * w * d)
        
        return latent_c_flat, context_mask

    def p_losses(self, x_start, t, context=None, context_mask=None, target_id=None, noise=None):
        b, c, d, h, w = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        
        # Call denoise_fn with new signature
        x_recon = self.denoise_fn(x_noisy, t, context=context, context_mask=context_mask, target_id=target_id)

        # Calculate base loss without reduction
        if self.loss_type == 'l1':
            loss = (noise - x_recon).abs()
        elif self.loss_type == 'l2':
            loss = F.mse_loss(x_recon, noise, reduction='none')
        else:
            raise NotImplementedError()

        # Min-SNR Weighting Strategy (gamma=5.0)
        # SNR = alphas_cumprod / (1 - alphas_cumprod)
        alphas_cumprod = self.alphas_cumprod.to(t.device)[t]
        snr = alphas_cumprod / (1 - alphas_cumprod)
        gamma = 5.0
        
        # Weight for noise prediction: min(1, gamma / snr)
        min_snr_weight = torch.clamp(gamma / snr, max=1.0)
        
        # Reshape for broadcasting [B, 1, 1, 1, 1] for 3D latent
        # x_start shape is [B, C, D, H, W], so we need 5 dimensions
        min_snr_weight = min_snr_weight.view(-1, 1, 1, 1, 1)
        
        # Apply weighting and reduce mean
        loss = (loss * min_snr_weight).mean()

        return loss

    def forward(self, target_volume, target_id, cond_volumes=None, cond_ids=None, cond_padding_mask=None, *args, **kwargs):
        """
        Training forward pass.
        target_volume: [B, 1, D, H, W]
        target_id: [B]
        cond_volumes: [B, K, D, H, W]
        cond_ids: [B, K]
        cond_padding_mask: [B, K]
        """
        with torch.no_grad():
            latent_x = self.encode(target_volume)
            
        b, c, h, w, d = latent_x.shape
        device = latent_x.device
        assert h == self.latent_size and w == self.latent_size and d == self.latent_depth, \
            f'latent spatial dims must be ({self.latent_size}, {self.latent_size}, {self.latent_depth}), got ({h}, {w}, {d})'
        
        # Prepare context (modality embedding allows gradients)
        context, context_mask = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(latent_x, t, context=context, context_mask=context_mask, target_id=target_id, *args, **kwargs)

    def p_mean_variance(self, x, t, context=None, context_mask=None, target_id=None, clip_denoised=True):
        noise_pred = self.denoise_fn(x, t, context=context, context_mask=context_mask, target_id=target_id)
        x_recon = self.predict_start_from_noise(x, t=t, noise=noise_pred)

        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def sample(self, batch_size=1, target_id=None, cond_volumes=None, cond_ids=None, cond_padding_mask=None):
        context, context_mask = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        
        latent_shape = (batch_size, self.channels, self.latent_size, self.latent_size, self.latent_depth)
        
        # Sample in latent space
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
        import numpy as np
        context, context_mask = self._prepare_context(cond_volumes, cond_ids, cond_padding_mask)
        
        latent_shape = (batch_size, self.channels, self.latent_size, self.latent_size, self.latent_depth)
        device = self.betas.device
        
        # Create DDIM timestep subsequence (evenly spaced, descending)
        ddim_timesteps = np.linspace(0, self.num_timesteps - 1, ddim_steps, dtype=np.int64)
        ddim_timesteps = np.flip(ddim_timesteps).copy()
        
        alphas_cumprod = self.alphas_cumprod
        img = torch.randn(latent_shape, device=device)
        
        from tqdm import tqdm
        for i in tqdm(range(len(ddim_timesteps)), desc='DDIM sampling'):
            t_idx = int(ddim_timesteps[i])
            t_batch = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)
            
            # Predict noise
            noise_pred = self.denoise_fn(img, t_batch, context=context,
                                         context_mask=context_mask, target_id=target_id)
            
            # Get alpha values
            alpha_t = alphas_cumprod[t_idx]
            if i < len(ddim_timesteps) - 1:
                alpha_t_prev = alphas_cumprod[int(ddim_timesteps[i + 1])]
            else:
                alpha_t_prev = torch.tensor(1.0, device=device)
            
            # Predict x0
            x0_pred = (img - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            
            # DDIM update
            sigma = eta * torch.sqrt(
                (1 - alpha_t_prev) / (1 - alpha_t + 1e-8) * (1 - alpha_t / (alpha_t_prev + 1e-8))
            )
            dir_xt = torch.sqrt(torch.clamp(1 - alpha_t_prev - sigma**2, min=0)) * noise_pred
            noise = torch.randn_like(img) if (eta > 0 and i < len(ddim_timesteps) - 1) else 0
            
            img = torch.sqrt(alpha_t_prev) * x0_pred + dir_xt + sigma * noise
        
        # Decode latent to pixel space
        image_samples = self.decode(img)
        return image_samples
