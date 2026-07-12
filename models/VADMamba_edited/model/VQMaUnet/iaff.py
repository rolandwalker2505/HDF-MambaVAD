import torch
import torch.nn as nn


class iAFF(nn.Module):
    '''
    Iterative Attentional Feature Fusion (iAFF)
    Code gốc từ: open-aff-master/aff_pytorch/aff_net/fusion.py
    '''

    def __init__(self, channels=64, r=4):
        super(iAFF, self).__init__()
        inter_channels = int(channels // r)

        # --- MODULE ATTENTION LẦN 1 ---
        # Nhánh Local (Cục bộ): Giữ nguyên kích thước HxW
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # Nhánh Global (Toàn cục): Pooling về 1x1
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # --- MODULE ATTENTION LẦN 2 ---
        # Nhánh Local 2
        self.local_att2 = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        # Nhánh Global 2
        self.global_att2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        x = x.permute(0, 3, 1, 2)
        residual = residual.permute(0, 3, 1, 2)

        # Bước 1: Tính Attention từ tổng đầu vào (x + residual)
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)

        # Tạo feature trung gian (xi)
        xi = x * wei + residual * (1 - wei)

        # Bước 2: Tính Attention lần 2 từ feature trung gian (xi)
        # Đây là bước "Iterative" để tinh chỉnh trọng số
        xl2 = self.local_att2(xi)
        xg2 = self.global_att2(xi)
        xlg2 = xl2 + xg2
        wei2 = self.sigmoid(xlg2)

        # Output cuối cùng
        xo = x * wei2 + residual * (1 - wei2)
        return xo.permute(0, 2, 3, 1)