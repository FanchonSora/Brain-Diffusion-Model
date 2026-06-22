import torch
from generative.networks.nets import AutoencoderKL
from diffusion_model.unet_brats import create_model
from diffusion_model.latent_trainer import LatentGaussianDiffusion

def test_shapes():
    print("Initializing test...")
    batch_size = 2
    cond_mods = 2
    target_mods = 2
    img_size = 192
    depth_size = 144
    ae_latent_dim = 4
    
    # 1. Initialize AE
    print("Creating AutoencoderKL...")
    autoencoder = AutoencoderKL(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_channels=[32, 64, 64],
        latent_channels=ae_latent_dim,
        num_res_blocks=2,
        norm_num_groups=32,
        attention_levels=(False, False, False),
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
    ).cuda().eval()
    
    # Fake data
    print(f"Creating fake data: cond [{batch_size}, {cond_mods}, {depth_size}, {img_size}, {img_size}]")
    cond_tensors = torch.randn(batch_size, cond_mods, depth_size, img_size, img_size).cuda()
    target_tensors = torch.randn(batch_size, target_mods, depth_size, img_size, img_size).cuda()
    
    # 2. Init LatentGaussianDiffusion
    print("Creating UNet...")
    in_channels = ae_latent_dim * (cond_mods + target_mods)
    out_channels = ae_latent_dim * target_mods
    latent_size = img_size // 4 # downsample factor = 2^(len(num_channels)-1) = 2^2 = 4
    
    unet = create_model(
        image_size=latent_size,
        num_channels=64,
        num_res_blocks=2,
        in_channels=in_channels,
        out_channels=out_channels,
        use_fp16=False,
    ).cuda()
    
    print("Creating LatentGaussianDiffusion...")
    diffusion = LatentGaussianDiffusion(
        denoise_fn=unet,
        autoencoder=autoencoder,
        latent_size=latent_size,
        latent_depth=depth_size // 4,
        scale_factor=1.0,
        image_size=img_size,
        depth_size=depth_size,
        channels=target_mods * ae_latent_dim,
        timesteps=100,
        loss_type='l1',
        with_condition=True,
    ).cuda()
    
    # 3. Test forward (Loss computation)
    print("Testing forward (loss)...")
    loss = diffusion(target_tensors, condition_tensors=cond_tensors)
    print(f"Computed Loss shape: {loss.shape}")
    
    # 4. Test sample
    print("Testing sample...")
    samples = diffusion.sample(batch_size=batch_size, condition_tensors=cond_tensors)
    print(f"Generated samples shape: {samples.shape}")
    print("Test passed successfully!")

if __name__ == '__main__':
    test_shapes()
