import os
import torch
import numpy as np
import nibabel as nib
from generative.networks.nets import AutoencoderKL
from dataset_unified_latent import build_unified_dataloader

def test_ae_reconstruction(ae_weights_path='./results_ae/checkpoints/ae_latest.pt'):
    # 1. Khởi tạo lại Autoencoder với đúng cấu trúc đã train
    print("1. Khởi tạo AutoencoderKL...")
    autoencoder = AutoencoderKL(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        num_channels=[32, 64, 64],
        latent_channels=4,
        num_res_blocks=2,
        norm_num_groups=32,
        attention_levels=(False, False, False),
        with_encoder_nonlocal_attn=False,
        with_decoder_nonlocal_attn=False,
    ).cuda()

    # 2. Load weights
    if not os.path.exists(ae_weights_path):
        print(f"[LỖI] Không tìm thấy file weights: {ae_weights_path}")
        return

    print(f"2. Load weights từ {ae_weights_path}...")
    ckpt = torch.load(ae_weights_path, map_location='cuda')
    if isinstance(ckpt, dict) and 'autoencoder' in ckpt:
        autoencoder.load_state_dict(ckpt['autoencoder'])
    else:
        autoencoder.load_state_dict(ckpt)
    autoencoder.eval()

    # 3. Lấy 1 mẫu từ dataset để test
    print("3. Đang load dữ liệu test...")
    _, val_dataloader = build_unified_dataloader(
        data_root='dataset/brats2021',
        input_size=192,
        depth_size=144,
        batch_size=1,
        num_workers=1,
        modality_dropout_prob=0.0,
        max_missing=0,
        min_conditions=3,
        training=False,
        split='val',
    )
    
    # Lấy batch đầu tiên
    batch = next(iter(val_dataloader))
    
    # Ở đây ta lấy target_volume làm mẫu test (ảnh gốc chuẩn hoá về [-1, 1])
    original_volume = batch['target_volume'].cuda() # [1, 1, 192, 192, 144]
    
    print("4. Đang encode và decode qua Autoencoder...")
    with torch.no_grad():
        # Encode (ra latent space)
        if hasattr(autoencoder, 'encode_stage_2_inputs'):
            z = autoencoder.encode_stage_2_inputs(original_volume)
        else:
            z, _ = autoencoder.encode(original_volume)
        
        print(f"   Shape của Latent: {z.shape}")
            
        # Decode (khôi phục lại ảnh)
        if hasattr(autoencoder, 'decode_stage_2_outputs'):
            reconstructed_volume = autoencoder.decode_stage_2_outputs(z)
        else:
            reconstructed_volume = autoencoder.decode(z)
            
    print("5. Đang lưu file NIfTI để kiểm tra...")
    
    # Hàm helper lưu NIfTI
    def save_nifti(tensor, filename):
        img_np = tensor.squeeze().cpu().numpy()
        # Ảnh đang ở range [-1, 1], ta giữ nguyên hoặc map về [0, 1] cho dễ xem tuỳ bạn,
        # nhưng tốt nhất cứ lưu raw để soi sự khác biệt.
        # Ở đây ta clamp nhẹ tránh lỗi hiển thị ngoài khoảng nếu có
        img_np = np.clip((img_np + 1.0) / 2.0, 0.0, 1.0)
        
        # Reshape nếu cần (trong dataset shape là H,W,D, nhưng tuỳ affine của gốc)
        img_np = img_np.reshape([192, 192, 144])
        
        # Thử lấy affine mặc định
        ref = nib.load("reference_brats.nii.gz") if os.path.exists("reference_brats.nii.gz") else None
        affine = ref.affine if ref else np.eye(4)
        
        nib_img = nib.Nifti1Image(img_np, affine=affine)
        nib.save(nib_img, filename)
        print(f"   Đã lưu: {filename}")

    # Tạo thư mục output nếu chưa có
    os.makedirs('results_ae/results_ae_test', exist_ok=True)
    
    save_nifti(original_volume, 'results_ae_test/original.nii.gz')
    save_nifti(reconstructed_volume, 'results_ae_test/reconstructed.nii.gz')
    print("\n[HOÀN THÀNH] Mở 2 file trong folder 'results_ae_test' bằng ITK-SNAP hoặc 3D Slicer để so sánh độ mờ!")

if __name__ == "__main__":
    test_ae_reconstruction()
