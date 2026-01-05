# -*- coding: utf-8 -*-
"""
7_multimodal_fusion.py

定义多模态 2D + 3D + Radiomics + Transformer 融合的模型架构。
本脚本不包含数据读取和训练逻辑，仅提供可复用的网络模块。

使用方式（在 Spyder 中）：
    1) 先 runfile 这个脚本，加载所有类到当前控制台
    2) 再 runfile 8_train_multimodal.py 开始训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ==================== 3D ResNet18 编码器 ====================

class BasicBlock3D(nn.Module):
    """3D ResNet 的基本残差块（简化版，类似 ResNet18）。"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_planes, planes,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(
            planes, planes,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = F.relu(out, inplace=True)
        return out


class ResNet3DEncoder(nn.Module):
    """
    轻量级 3D ResNet18 编码器：
        输入:  (B, 1, D, H, W)
        输出:  (B, out_dim)
    """

    def __init__(self, in_channels=1, base_channels=32, out_dim=256):
        super().__init__()
        self.in_planes = base_channels

        self.conv1 = nn.Conv3d(
            in_channels,
            base_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(base_channels)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # 对应 ResNet18 的 4 个 stage，每个只堆 1 个 block，保持轻量级
        self.layer1 = self._make_layer(BasicBlock3D, base_channels,     num_blocks=1, stride=1)
        self.layer2 = self._make_layer(BasicBlock3D, base_channels * 2, num_blocks=1, stride=2)
        self.layer3 = self._make_layer(BasicBlock3D, base_channels * 4, num_blocks=1, stride=2)
        self.layer4 = self._make_layer(BasicBlock3D, base_channels * 8, num_blocks=1, stride=2)

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(base_channels * 8 * BasicBlock3D.expansion, out_dim)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, stride=s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, 1, D, H, W)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)           # (B, C, 1, 1, 1)
        x = x.view(x.size(0), -1)         # (B, C)
        x = self.fc(x)                    # (B, out_dim)
        return x


# ==================== 2D MobileNetV2 编码器 ====================

class MobileNetV2Backbone(nn.Module):
    """
    2D 图像编码器：
        - 使用 torchvision.models.mobilenet_v2
        - 提取 2D 切片特征，再投影到 out_dim
    """

    def __init__(
        self,
        out_dim: int = 256,
        pretrained: bool = True,
        dropout: float = 0.4,
        freeze_features: bool = True,
    ):
        super().__init__()
        print(
            f"[INFO] 构建 MobileNetV2Backbone: out_dim={out_dim}, "
            f"pretrained={pretrained}, dropout={dropout}, "
            f"freeze_features={freeze_features}"
        )
        self.out_dim = out_dim

        backbone = models.mobilenet_v2(pretrained=pretrained)
        self.features = backbone.features  # 卷积特征层

        if freeze_features:
            for p in self.features.parameters():
                p.requires_grad = False
            print("[INFO] -> 冻结 MobileNetV2 特征提取部分参数。")

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.in_features = backbone.last_channel

        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.in_features, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # x: (B, 3, H, W)
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.proj(x)  # (B, out_dim)
        return x


# ==================== 注意力池化 ====================

class AttentionPooling(nn.Module):
    """
    简单的可学习注意力池化：
        输入:  (B, T, C)
        输出:  (B, C) 以及注意力权重 (B, T)
    """

    def __init__(self, input_dim: int, attn_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, attn_dim)
        self.fc2 = nn.Linear(attn_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: (B, T, C)
        h = torch.tanh(self.fc1(x))       # (B, T, attn_dim)
        h = self.dropout(h)
        scores = self.fc2(h).squeeze(-1)  # (B, T)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)     # (B, T)
        out = torch.bmm(attn.unsqueeze(1), x)    # (B, 1, C)
        out = out.squeeze(1)                     # (B, C)
        return out, attn


# ==================== 多模态融合主网络 ====================

class MultiModalFusionNet(nn.Module):
    """
    多模态网络：
        - 3D 分支: ResNet3DEncoder -> 3D token
        - 2D 分支: MobileNetV2 -> BiLSTM -> Attention -> 2D token
        - Radiomics 分支: MLP -> Radio token
        - 三个 token 通过 TransformerEncoder 融合
        - 分类头输出最终类别

    前向输入:
        vol3d:      (B, 1, D, H, W)
        imgs2d:     (B, N, 3, H, W)
        radio_feats:(B, F)
    """

    def __init__(
        self,
        num_classes: int,
        radio_in_dim: int,
        n_slices_2d: int = 9,
        backbone3d_out: int = 256,
        backbone2d_out: int = 256,
        lstm_hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.n_slices_2d = n_slices_2d

        # 3D 分支
        self.backbone3d = ResNet3DEncoder(
            in_channels=1,
            base_channels=32,
            out_dim=backbone3d_out,
        )

        # 2D 分支：每一张切片编码，再通过 BiLSTM+Attention 聚合
        self.backbone2d = MobileNetV2Backbone(
            out_dim=backbone2d_out,
            pretrained=True,
            dropout=0.4,
            freeze_features=True,
        )
        self.lstm2d = nn.LSTM(
            input_size=backbone2d_out,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
            bidirectional=True,
        )
        lstm_out_dim = lstm_hidden_dim * 2
        self.attn2d = AttentionPooling(
            input_dim=lstm_out_dim,
            attn_dim=lstm_hidden_dim,
            dropout=0.2,
        )

        # Radiomics 分支：简单两层 MLP
        self.radio_mlp = nn.Sequential(
            nn.Linear(radio_in_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )
        radio_out_dim = 128

        # 将三路特征映射到同一维度，作为 Transformer 的 token
        d_model = 256
        self.proj3d = nn.Linear(backbone3d_out, d_model)
        self.proj2d = nn.Linear(lstm_out_dim, d_model)
        self.proj_radio = nn.Linear(radio_out_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # 分类头：3 个 token 展平
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, vol3d, imgs2d, radio_feats):
        """
        vol3d:      (B, 1, D, H, W)
        imgs2d:     (B, N, 3, H, W)
        radio_feats:(B, F)
        """
        B, N, C, H, W = imgs2d.shape

        # ===== 3D 分支 =====
        f3d = self.backbone3d(vol3d)          # (B, C3)
        token3d = self.proj3d(f3d)            # (B, d_model)

        # ===== 2D 分支 =====
        x2d = imgs2d.view(B * N, C, H, W)
        feat2d = self.backbone2d(x2d)         # (B*N, C2)
        feat2d = feat2d.view(B, N, -1)        # (B, N, C2)

        lstm_out, _ = self.lstm2d(feat2d)     # (B, N, 2*hidden)
        bag2d, attn2d = self.attn2d(lstm_out) # (B, 2*hidden), (B, N)
        token2d = self.proj2d(bag2d)          # (B, d_model)

        # ===== Radiomics 分支 =====
        f_radio = self.radio_mlp(radio_feats) # (B, 128)
        token_radio = self.proj_radio(f_radio) # (B, d_model)

        # ===== Transformer 融合 =====
        tokens = torch.stack([token3d, token2d, token_radio], dim=1)  # (B, 3, d_model)
        fused = self.transformer(tokens)                              # (B, 3, d_model)

        fused_flat = fused.reshape(B, -1)       # (B, 3*d_model)
        logits = self.classifier(fused_flat)    # (B, num_classes)

        return logits, attn2d
