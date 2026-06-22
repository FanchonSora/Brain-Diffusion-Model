import torch
import torch.nn as nn
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
import copy

class LatentGaussianDiffusion(GaussianDiffusion):
    def __init__(self, denoise_fn, autoencoder, latent_size, latent_depth, scale_factor=1.0, *args, **kwargs):
        super().__init__(denoise_fn, *args, **kwargs)
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor
        self.latent_size = latent_size
        self.latent_depth = latent_depth
        
        # Freeze autoencoder
        for param in self.autoencoder.parameters():
            param.requires_grad = False
        self.autoencoder.eval()

    @torch.no_grad()
    def encode(self, x):
        """
        Encode input images to latent space.
        Supports multi-channel input by encoding each channel independently and concatenating.
        Input:  x [B, num_modalities, D, H, W]
        Output: latent [B, num_modalities * latent_dim, d, h, w]
        """
        self.autoencoder.eval()
        latents = []
        for i in range(x.shape[1]):
            x_i = x[:, i:i+1, ...]  # [B, 1, D, H, W]
            if hasattr(self.autoencoder, 'encode_stage_2_inputs'):
                latent_i = self.autoencoder.encode_stage_2_inputs(x_i) * self.scale_factor
            else:
                z_mu, z_sigma = self.autoencoder.encode(x_i)
                latent_i = z_mu * self.scale_factor
            latents.append(latent_i)
        
        return torch.cat(latents, dim=1)

    @torch.no_grad()
    def decode(self, latent):
        """
        Decode latent vectors back to image space.
        Each modality has `latent_channels` channels in the latent.
        Input:  latent [B, num_modalities * latent_dim, d, h, w]
        Output: images [B, num_modalities, D, H, W]
        """
        self.autoencoder.eval()
        latent = latent / self.scale_factor
        
        latent_channels = self.autoencoder.latent_channels if hasattr(self.autoencoder, 'latent_channels') else 4
        
        recons = []
        for i in range(0, latent.shape[1], latent_channels):
            latent_i = latent[:, i:i+latent_channels, ...]
            if hasattr(self.autoencoder, 'decode_stage_2_outputs'):
                recon_i = self.autoencoder.decode_stage_2_outputs(latent_i)
            else:
                recon_i = self.autoencoder.decode(latent_i)
            recons.append(recon_i)
            
        return torch.cat(recons, dim=1)

    def _build_condition_with_mask(self, latent_c, avail_mask):
        """
        Concatenate the availability mask as extra spatial channels onto
        the latent condition tensor.
        
        latent_c:   [B, num_modalities * latent_dim, d, h, w]
        avail_mask:  [B, num_modalities]
        Returns:     [B, num_modalities * latent_dim + num_modalities, d, h, w]
        """
        if avail_mask is None:
            return latent_c
        b, c, d, h, w = latent_c.shape
        # [B, num_modalities] → [B, num_modalities, 1, 1, 1] → broadcast to [B, num_modalities, d, h, w]
        mask_spatial = avail_mask[:, :, None, None, None].expand(-1, -1, d, h, w)
        return torch.cat([latent_c, mask_spatial], dim=1)

    def forward(self, x, condition_tensors=None, avail_mask=None, *args, **kwargs):
        """
        Training forward pass.
        x:                 [B, 4, D, H, W]  — all 4 modalities (ground truth)
        condition_tensors: [B, 4, D, H, W]  — masked modalities (missing ones zeroed)
        avail_mask:        [B, 4]            — 1=available, 0=missing
        """
        with torch.no_grad():
            # Encode target (all modalities)
            latent_x = self.encode(x)
            
            # Encode condition (masked modalities)
            if self.with_condition and condition_tensors is not None:
                latent_c = self.encode(condition_tensors)
                latent_c = self._build_condition_with_mask(latent_c, avail_mask)
            else:
                latent_c = None
                
        b, c, d, h, w = latent_x.shape
        device = latent_x.device
        assert h == self.latent_size and w == self.latent_size, \
            f'height and width of latent must be {self.latent_size}, but now h={h} and w={w}'
        
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(latent_x, t, condition_tensors=latent_c, *args, **kwargs)

    @torch.no_grad()
    def sample(self, batch_size=2, condition_tensors=None, avail_mask=None):
        """
        Inference: generate all 4 modalities given masked condition + mask.
        condition_tensors: [B, 4, D, H, W]  — available modalities (others zeroed)
        avail_mask:        [B, 4]            — 1=available, 0=missing
        """
        # Encode conditions
        if self.with_condition and condition_tensors is not None:
            latent_c = self.encode(condition_tensors)
            latent_c = self._build_condition_with_mask(latent_c, avail_mask)
        else:
            latent_c = None

        latent_shape = (batch_size, self.channels, self.latent_depth, self.latent_size, self.latent_size)
        
        # Sample in latent space
        latent_samples = self.p_sample_loop(latent_shape, condition_tensors=latent_c)

        # Decode latent → image space
        image_samples = self.decode(latent_samples)
        return image_samples
