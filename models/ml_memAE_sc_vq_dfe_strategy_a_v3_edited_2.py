import torch
import torch.nn as nn
import torch.nn.functional as F
from models.basic_modules import *

try:
    from .vector_quantize_pytorch.vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize
except:
    from models.vector_quantize_pytorch.vector_quantize_pytorch.vector_quantize_pytorch import VectorQuantize


def reshape_to_5d(flow_4d, T):
    B, C, H, W = flow_4d.shape
    assert C == 2 * T, f"Expected C={2*T}, got C={C}"
    flow_5d = flow_4d.reshape(B, 2, T, H, W)
    flow_5d = flow_5d.permute(0, 2, 1, 3, 4)
    return flow_5d


def preprocess_flow_simplified(x, T, eps=1e-8, mag_threshold=0.1):
    B, _, H, W = x.shape
    flow_5d = reshape_to_5d(x, T)

    u = flow_5d[:, :, 0]  # [B, T, H, W]
    v = flow_5d[:, :, 1]  # [B, T, H, W]

    mag = torch.sqrt(u ** 2 + v ** 2 + eps)  # [B, T, H, W]

    mask = (mag > mag_threshold).float()
    u_norm = u / (mag + eps)
    v_norm = v / (mag + eps)
    u_final = u_norm * mask + u * (1 - mask)
    v_final = v_norm * mask + v * (1 - mask)

    dir_5d = torch.stack([u_final, v_final], dim=2)  # [B, T, 2, H, W]
    dir_5d = dir_5d.permute(0, 2, 1, 3, 4)  # [B, 2, T, H, W]
    dir = dir_5d.reshape(B, 2 * T, H, W)  # [B, 2*T, H, W]

    return mag, dir

class MagnitudeEncoder_Wide(nn.Module):
    def __init__(self, seq_len=1, features_root=32):
        super().__init__()

        self.in_conv = inconv(seq_len, features_root * 2)  # 1 → 64
        self.down_1 = down(features_root * 2, features_root * 2)  # 64 → 64
        self.down_2 = down(features_root * 2, features_root * 4)  # 64 → 128
        self.down_3 = down(features_root * 4, features_root * 8)  # 128 → 256

    def forward(self, mag):
        m0 = self.in_conv(mag)
        m1 = self.down_1(m0)
        m2 = self.down_2(m1)
        m3 = self.down_3(m2)
        return m0, m1, m2, m3


class DirectionEncoder(nn.Module):
    def __init__(self, num_in_ch=2, seq_len=1, features_root=32):
        super().__init__()

        self.in_conv = inconv(num_in_ch * seq_len, features_root)
        self.down_1 = down(features_root, features_root * 2)
        self.down_2 = down(features_root * 2, features_root * 4)
        self.down_3 = down(features_root * 4, features_root * 8)

    def forward(self, dir):
        d0 = self.in_conv(dir)
        d1 = self.down_1(d0)
        d2 = self.down_2(d1)
        d3 = self.down_3(d2)
        return d0, d1, d2, d3


class FusionModule_SimpleMagnitudeGating(nn.Module):
    def __init__(self, mag_channels, dir_channels, alpha=1.0):
        super().__init__()

        # Gate generation from magnitude
        self.mag_to_gate = nn.Sequential(
            nn.Conv2d(mag_channels, mag_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mag_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # Projection if dimensions don't match
        self.proj = None
        if mag_channels != dir_channels:
            self.proj = nn.Conv2d(mag_channels, dir_channels, kernel_size=1)

        # Learnable fusion weight
        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))

    def forward(self, f_dir, f_mag):
        gate = self.mag_to_gate(f_mag)  # [B, 1, H, W]

        f_dir_gated = f_dir * (1.0 + self.alpha * gate)

        if self.proj is not None:
            f_mag_proj = self.proj(f_mag)
        else:
            f_mag_proj = f_mag

        fused = f_dir_gated + 0.1 * f_mag_proj

        return fused


class ProgressiveRefinementModule(nn.Module):
    def __init__(self, in_channels, reduction=4, dropout=0.15):  # ← Tăng dropout
        super().__init__()
        mid_channels = max(in_channels // reduction, 16)

        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),

            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),

            nn.Conv2d(mid_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.refine(x)
        out = self.relu(x + residual)
        return out


class ProgressiveDecoder(nn.Module):
    def __init__(self, features_root, num_out_ch, skip_ops, reduction=4, dropout=0.0):
        super().__init__()

        self.up_3 = up(features_root * 8, features_root * 4, op=skip_ops[-1])  # 256→128
        self.up_2 = up(features_root * 4, features_root * 2, op=skip_ops[-2])  # 128→64
        self.up_1 = up(features_root * 2, features_root, op=skip_ops[-3])      # 64→32

        self.refine_3 = ProgressiveRefinementModule(features_root * 4, reduction=reduction, dropout=dropout)  # 128 channels
        self.refine_2 = ProgressiveRefinementModule(features_root * 2, reduction=reduction, dropout=dropout)  # 64 channels
        self.refine_1 = ProgressiveRefinementModule(features_root, reduction=reduction, dropout=dropout)      # 32 channels

        self.out_conv = outconv(features_root, num_out_ch)

    def forward(self, f3_q, f2, f1, f0):
        x = self.up_3(f3_q, f2)
        x = self.refine_3(x)

        x = self.up_2(x, f1)
        x = self.refine_2(x)

        x = self.up_1(x, f0)
        x = self.refine_1(x)

        out = self.out_conv(x)

        return out


class ML_MemAE_SC_VQ_DFE(nn.Module):
    def __init__(self, num_in_ch, seq_len, features_root,
                 num_slots, shrink_thres, mem_usage, skip_ops,
                 alpha_fusion=1.0, mag_threshold=0.1, mag_loss_weight=0.3,
                 reduction=4, dropout_rate=0.0):
        super().__init__()

        self.seq_len = seq_len
        self.mag_threshold = mag_threshold
        self.mag_loss_weight = mag_loss_weight

        self.mag_encoder = MagnitudeEncoder_Wide(seq_len, features_root)

        self.dir_encoder = DirectionEncoder(num_in_ch, seq_len, features_root)

        self.fusion_0 = FusionModule_SimpleMagnitudeGating(
            features_root * 2,  # mag: 64
            features_root,      # dir: 32
            alpha_fusion
        )
        self.fusion_1 = FusionModule_SimpleMagnitudeGating(
            features_root * 2,  # mag: 64
            features_root * 2,  # dir: 64
            alpha_fusion
        )
        self.fusion_2 = FusionModule_SimpleMagnitudeGating(
            features_root * 4,  # mag: 128
            features_root * 4,  # dir: 128
            alpha_fusion
        )
        self.fusion_3 = FusionModule_SimpleMagnitudeGating(
            features_root * 8,  # mag: 256
            features_root * 8,  # dir: 256
            alpha_fusion
        )
        self.vq = VectorQuantize(
            dim=features_root * 8,  # 256
            codebook_size=512,
            decay=0.99,  # EMA decay
            commitment_weight=2.0, # 1.0; 5.0
            accept_image_fmap=True,
            threshold_ema_dead_code=2
        )

        self.decoder = ProgressiveDecoder(
            features_root=features_root,
            num_out_ch=num_in_ch * seq_len,
            skip_ops=skip_ops,
            reduction=reduction,
            dropout=dropout_rate
        )

    def forward(self, x):
        mag, dir = preprocess_flow_simplified(
            x, self.seq_len,
            mag_threshold=self.mag_threshold
        )

        m0, m1, m2, m3 = self.mag_encoder(mag)
        d0, d1, d2, d3 = self.dir_encoder(dir)

        f0 = self.fusion_0(d0, m0)
        f1 = self.fusion_1(d1, m1)
        f2 = self.fusion_2(d2, m2)
        f3 = self.fusion_3(d3, m3)

        f3_q, indices, loss_vq = self.vq(f3)

        recon = self.decoder(f3_q, f2, f1, f0)

        mag_pred = torch.sqrt(recon[:, 0:1] ** 2 + recon[:, 1:2] ** 2 + 1e-8)
        loss_mag = F.mse_loss(mag_pred, mag)

        with torch.no_grad():
            indices_flat = indices.flatten()
            usage = torch.bincount(indices_flat, minlength=self.vq.codebook_size).float()
            prob = usage / (usage.sum() + 1e-10)
            entropy = -(prob * torch.log(prob + 1e-10)).sum()
            perplexity = torch.exp(entropy)
            unique_codes = (usage > 0).sum().item()

        outs = dict(
            recon=recon,
            att_weight3=None,
            att_weight2=None,
            att_weight1=None,
            loss_vq=loss_vq,
            loss_mag=loss_mag,
            perplexity=perplexity.item(),
            unique_codes=unique_codes,
            codebook_size=self.vq.codebook_size
        )

        return outs

