# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# -------------------- 工具模块 --------------------
class DropPath(nn.Module):
    """Stochastic Depth / DropPath"""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or (not self.training):
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x / keep_prob * random_tensor


class SEBlock(nn.Module):
    """轻量级 SE 通道注意力"""

    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.fc1 = nn.Conv2d(ch, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, ch, kernel_size=1)

        nn.init.kaiming_normal_(self.fc1.weight, mode="fan_in", nonlinearity="relu")
        if self.fc1.bias is not None:
            nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, mode="fan_in", nonlinearity="relu")
        if self.fc2.bias is not None:
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class MHSA(nn.Module):
    """Multi-Head Self-Attention for tokens: (B, N, C)"""

    def __init__(self, dim, num_heads=4, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class TransformerBlock(nn.Module):
    """标准 ViT Block（LN + MHSA + MLP），用于空间增强"""

    def __init__(
        self,
        dim,
        num_heads=4,
        mlp_ratio=2.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MHSA(
            dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        # x: (B, N, C)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# -------------------- 预训练 MobileNetV2 主干 + 轻量注意力增强 --------------------
class MobileNetV2BackboneWithAttn(nn.Module):
    """
    使用 torchvision 的 MobileNetV2 作为 backbone，
    在最后的 feature map 上加入：
      - SE 通道注意力
      - 一层轻量 Transformer 进行空间自注意力
    最后做 GAP + FC 映射到特征向量，用于后面的 BiLSTM 时序建模。
    """

    def __init__(
        self,
        out_dim=256,
        pretrained=True,
        attn_num_heads=4,
        attn_mlp_ratio=2.0,
        attn_drop=0.0,
        drop_path=0.1,
        fc_dropout=0.2,
    ):
        super().__init__()

        # ---- 加载预训练 MobileNetV2 ----
        try:
            # 新版 torchvision 写法
            backbone = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
            ) if pretrained else models.mobilenet_v2(weights=None)
        except (AttributeError, TypeError):
            # 兼容老版本 torchvision
            backbone = models.mobilenet_v2(pretrained=pretrained)

        self.features = backbone.features
        # mobilenet_v2.last_channel 通常为 1280
        self.feat_channels = getattr(backbone, "last_channel", 1280)

        # ---- 通道注意力 SE ----
        self.se = SEBlock(self.feat_channels, reduction=8)

        # ---- Tiny Transformer 空间注意力 ----
        self.spatial_tfm = TransformerBlock(
            dim=self.feat_channels,
            num_heads=attn_num_heads,
            mlp_ratio=attn_mlp_ratio,
            drop=attn_drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
        )

        # ---- 全局池化 + 映射到 out_dim ----
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.LayerNorm(self.feat_channels),
            nn.Linear(self.feat_channels, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout),
        )
        self.out_dim = out_dim

    def forward(self, x):
        """
        x: (B, 3, H, W)
        return: (B, out_dim)
        """
        # CNN 特征
        x = self.features(x)          # (B, C, H', W')
        x = self.se(x)                # 通道注意力

        B, C, H, W = x.shape
        # 空间展开为 tokens
        tokens = x.flatten(2).transpose(1, 2)  # (B, H'*W', C)
        tokens = self.spatial_tfm(tokens)      # (B, H'*W', C)
        x = tokens.transpose(1, 2).view(B, C, H, W)

        # 全局池化 + FC
        x = self.pool(x).flatten(1)   # (B, C)
        x = self.fc(x)                # (B, out_dim)
        return x


# -------------------- MobileNetV2 + BiLSTM + 注意力（患者级） --------------------
class MobileNetV2SeqBiLSTMAtt(nn.Module):
    """
    使用预训练 MobileNetV2 + 轻量注意力做切片级特征，
    然后 BiLSTM + 时间注意力，得到患者级预测。

    输入:
        x: (B, num_slices, 3, H, W)

    输出:
        logits: (B, num_classes)
    """

    def __init__(
        self,
        num_classes=5,
        num_slices=9,
        backbone_out_dim=256,
        lstm_hidden_dim=256,
        lstm_num_layers=1,
        lstm_dropout=0.1,
        attn_hidden_dim=128,
        fc_dropout=0.3,
        backbone_pretrained=True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_slices = num_slices

        # ---- 1) 预训练 MobileNetV2 backbone + 空间注意力 ----
        self.backbone = MobileNetV2BackboneWithAttn(
            out_dim=backbone_out_dim,
            pretrained=backbone_pretrained,
            attn_num_heads=4,
            attn_mlp_ratio=2.0,
            attn_drop=0.0,
            drop_path=0.1,
            fc_dropout=0.2,
        )

        # ---- 2) BiLSTM 做切片序列建模 ----
        self.lstm = nn.LSTM(
            input_size=backbone_out_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=True,
        )
        lstm_out_dim = lstm_hidden_dim * 2

        # ---- 3) 时间注意力（患者级）----
        self.attn_fc = nn.Sequential(
            nn.Linear(lstm_out_dim, attn_hidden_dim),
            nn.Tanh(),
            nn.Linear(attn_hidden_dim, 1),
        )

        # ---- 4) 分类头 ----
        self.cls_head = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Dropout(fc_dropout),
            nn.Linear(lstm_out_dim, num_classes),
        )

    def forward(self, x):
        """
        x: (B, num_slices, 3, H, W)
        """
        B, N, C, H, W = x.shape
        assert (
            N == self.num_slices
        ), f"Expect num_slices={self.num_slices}, but got {N}"

        # (B, N, 3, H, W) -> (B*N, 3, H, W)
        x = x.view(B * N, C, H, W)

        # 切片级特征: (B*N, 3, H, W) -> (B*N, F)
        feats = self.backbone(x)              # (B*N, backbone_out_dim)

        # 还原为序列: (B, N, F)
        feats = feats.view(B, N, -1)

        # BiLSTM: (B, N, F) -> (B, N, 2H)
        lstm_out, _ = self.lstm(feats)        # (B, N, lstm_out_dim)

        # 时间注意力: 得到 (B, N) 权重
        attn_score = self.attn_fc(lstm_out).squeeze(-1)  # (B, N)
        attn_weight = torch.softmax(attn_score, dim=1)   # (B, N)

        # 加权求和得到患者级特征: (B, 2H)
        context = torch.sum(lstm_out * attn_weight.unsqueeze(-1), dim=1)

        # 分类
        logits = self.cls_head(context)       # (B, num_classes)
        return logits


# -------------------- 简单自检 --------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_classes = 5
    num_slices = 9
    model = MobileNetV2SeqBiLSTMAtt(
        num_classes=num_classes,
        num_slices=num_slices,
        backbone_out_dim=256,
        lstm_hidden_dim=256,
        lstm_num_layers=1,
        lstm_dropout=0.1,
        attn_hidden_dim=128,
        fc_dropout=0.3,
        backbone_pretrained=False,  # 自检时可先关掉预训练
    ).to(device)

    x = torch.randn(2, num_slices, 3, 224, 224).to(device)
    y = model(x)
    print("Output shape:", y.shape)  # 期望: (2, 5)
