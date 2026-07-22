import numpy as np
import torch

from dataset_unified_latent import UnifiedCrossAttentionDataset, to_model_layout
from diffusion_model.modules import AdaptiveCrossAttentionBlock
from train_latent_brats import compute_val_metrics, get_sanity_check_expected_shape


def test_single_volume_reorders_to_channel_first_layout():
    volume = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    out = to_model_layout(volume)
    assert out.shape == (4, 2, 3)
    assert torch.equal(out[0], volume[0, 0, :]) is False


def test_batched_condition_tensor_reorders_to_depth_first_layout():
    cond = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    out = to_model_layout(cond)
    assert out.shape == (2, 5, 3, 4)


def test_collate_fn_handles_channel_first_target_tensor():
    sample = {
        'target_volume': torch.randn(1, 4, 6, 6),
        'target_id': torch.tensor(0),
        'cond_volumes': torch.randn(2, 4, 6, 6),
        'cond_ids': torch.tensor([1, 2]),
        'cond_padding_mask': torch.tensor([True, True]),
        'cond_mask': torch.tensor([1.0, 0.0, 1.0]),
        'num_conditions': 2,
        'case_name': 'case0',
    }
    batch = [sample]
    out = UnifiedCrossAttentionDataset.collate_fn(batch)
    assert out['target_volume'].shape == (1, 1, 4, 6, 6)
    assert out['cond_volumes'].shape == (1, 2, 4, 6, 6)


def test_adaptive_cross_attention_block_initializes_with_small_channel_count():
    block = AdaptiveCrossAttentionBlock(
        channels=8,
        context_dim=8,
        num_heads=1,
        num_head_channels=8,
        use_checkpoint=False,
        num_modalities=4,
        use_gating=True,
    )
    assert block is not None


def test_compute_val_metrics_returns_finite_values_for_nan_predictions():
    pred = torch.tensor([[[[float('nan')]]]], dtype=torch.float32)
    target = torch.tensor([[[[0.0]]]], dtype=torch.float32)

    mae, mse, psnr, ssim = compute_val_metrics(pred, target)

    assert np.isfinite(mae)
    assert np.isfinite(mse)
    assert np.isfinite(psnr)
    assert np.isfinite(ssim)


def test_sanity_check_expected_shape_uses_input_volume_shape():
    expected = get_sanity_check_expected_shape(input_size=192, depth_size=144, downsample_factor=2)
    assert expected == (144, 192, 192)
