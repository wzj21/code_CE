# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------- Ghost 模块 -----------------
class GhostModule(nn.Module):
    """
    GhostModule: 少量真实卷积 + 廉价 depthwise 卷积 生成更多“幽灵特征”
    用于降低 1x1 卷积参数量
    """
    def __init__(self, in_ch, out_ch, ratio=2, kernel_size=1, stride=1, dw_kernel_size=3):
        super().__init__()
        self.out_ch = out_ch
        init_channels = int(math.ceil(out_ch / ratio))
        new_channels  = init_channels * (ratio - 1)

        # 主分支：正常卷积
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_ch, init_channels, kernel_size, stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True)
        )

        # 廉价分支：depthwise 卷积生成 ghost 特征
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_kernel_size, 1,
                      padding=dw_kernel_size // 2,
                      groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        out = out[:, :self.out_ch, :, :]
        return out


# ----------------- 轻量通道注意力 -----------------
class ChannelAttention(nn.Module):
    """
    超轻 SE：只做通道注意力，用于 skip 特征筛选
    """
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.fc1 = nn.Conv2d(ch, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, ch, kernel_size=1)

    def forward(self, x):
        # x: (B,C,H,W)
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return w


# ----------------- Ghost 残差块 -----------------
class CEGhostBlock(nn.Module):
    """
    我们自定义的轻量残差块:
      1) 1x1 expand
      2) 3x3 depthwise (stride 可为 1/2)
      3) 可选通道注意力 (SE)
      4) GhostModule project 到 out_ch
    """
    def __init__(self, in_ch, out_ch, stride=1, expansion=2, use_se=True):
        super().__init__()
        self.stride = stride
        self.use_res = (stride == 1 and in_ch == out_ch)

        hidden_ch = int(in_ch * expansion)

        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU(inplace=True)
        )

        self.dwconv = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=stride,
                      padding=1, groups=hidden_ch, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.ReLU(inplace=True)
        )

        self.use_se = use_se
        if use_se:
            self.se = ChannelAttention(hidden_ch, reduction=8)
        else:
            self.se = None

        self.project = GhostModule(hidden_ch, out_ch,
                                   ratio=2, kernel_size=1,
                                   stride=1, dw_kernel_size=3)

    def forward(self, x):
        identity = x

        out = self.expand(x)
        out = self.dwconv(out)

        if self.use_se:
            w = self.se(out)
            out = out * w

        out = self.project(out)

        if self.use_res:
            out = out + identity
        return out


# ----------------- 下采样块 -----------------
class DownBlock(nn.Module):
    """3x3 卷积 stride=2 做下采样"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# ----------------- 上采样 + 注意力 skip -----------------
class UpBlock(nn.Module):
    """
    双线性上采样 + skip 通道注意力 + CEGhostBlock
    注意：通道注意力只作用在 skip 上，避免 skip 和 x_up 通道数不一致导致相加报错
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.ca = ChannelAttention(skip_ch, reduction=8)
        self.fuse = CEGhostBlock(in_ch + skip_ch, out_ch,
                                 stride=1, expansion=2, use_se=False)

    def forward(self, x, skip):
        # x: decoder 低分辨率特征 (B, in_ch, H', W')
        # skip: encoder 特征 (B, skip_ch, H, W)
        x_up = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                             align_corners=False)

        # 用 skip 自己做通道注意力
        w = self.ca(skip)          # (B,skip_ch,1,1)
        skip_att = skip * w        # (B,skip_ch,H,W)

        # 拼接后用 Ghost 残差块融合
        x_cat = torch.cat([x_up, skip_att], dim=1)  # (B, in_ch+skip_ch, H, W)
        out = self.fuse(x_cat)
        return out


# ----------------- 轻量 ASPP 瓶颈 -----------------
class LiteASPP(nn.Module):
    """
    轻量 ASPP:
      - 1x1 conv
      - 3x3 depthwise dilated conv (d=1,3,5)
    全部用 depthwise + BN + ReLU，最后 1x1 融合
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        inter_ch = out_ch

        self.br0 = nn.Sequential(
            nn.Conv2d(in_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
            nn.ReLU(inplace=True)
        )

        self.br1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1,
                      dilation=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
            nn.ReLU(inplace=True)
        )

        self.br2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=3,
                      dilation=3, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
            nn.ReLU(inplace=True)
        )

        self.br3 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=5,
                      dilation=5, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(inter_ch * 4, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x0 = self.br0(x)
        x1 = self.br1(x)
        x2 = self.br2(x)
        x3 = self.br3(x)
        out = torch.cat([x0, x1, x2, x3], dim=1)
        out = self.project(out)
        return out


# ----------------- 改进版轻量分割网络 -----------------
class CEGhostLiteUNetV2(nn.Module):
    """
    CEGhostLiteUNetV2:
      Encoder: 3 次下采样, 分辨率到 1/8
      Bottleneck: LiteASPP 多尺度上下文
      Decoder: 3 个 UpBlock + 注意力 skip
    默认 in_ch=1, out_ch=1
    """
    def __init__(self, in_ch=1, out_ch=1, base_ch=16):
        super().__init__()

        c1 = base_ch            # 16
        c2 = base_ch * 2        # 32
        c3 = base_ch * 3        # 48
        c4 = base_ch * 4        # 64

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True)
        )

        # Encoder
        self.enc1 = CEGhostBlock(c1, c1, stride=1, expansion=2, use_se=True)  # H
        self.down1 = DownBlock(c1, c2)                                        # H/2
        self.enc2  = CEGhostBlock(c2, c2, stride=1, expansion=2, use_se=True) # H/2
        self.down2 = DownBlock(c2, c3)                                        # H/4
        self.enc3  = CEGhostBlock(c3, c3, stride=1, expansion=2, use_se=True) # H/4
        self.down3 = DownBlock(c3, c4)                                        # H/8
        self.enc4  = CEGhostBlock(c4, c4, stride=1, expansion=2, use_se=True) # H/8

        # Bottleneck: LiteASPP
        self.aspp = LiteASPP(c4, c4)                                         # H/8

        # Decoder: 3 个 UpBlock
        self.up3 = UpBlock(in_ch=c4, skip_ch=c3, out_ch=c3)   # H/8 -> H/4
        self.up2 = UpBlock(in_ch=c3, skip_ch=c2, out_ch=c2)   # H/4 -> H/2
        self.up1 = UpBlock(in_ch=c2, skip_ch=c1, out_ch=c1)   # H/2 -> H

        # 输出层
        self.out_conv = nn.Conv2d(c1, out_ch, kernel_size=1)

    def forward(self, x):
        H, W = x.shape[2], x.shape[3]

        # Encoder
        x0 = self.stem(x)     # (B,c1,H,W)
        e1 = self.enc1(x0)    # H
        d1 = self.down1(e1)   # H/2
        e2 = self.enc2(d1)    # H/2
        d2 = self.down2(e2)   # H/4
        e3 = self.enc3(d2)    # H/4
        d3 = self.down3(e3)   # H/8
        e4 = self.enc4(d3)    # H/8

        b  = self.aspp(e4)    # H/8

        # Decoder
        u3 = self.up3(b,  e3)         # H/4
        u2 = self.up2(u3, e2)         # H/2
        u1 = self.up1(u2, e1)         # H

        out = self.out_conv(u1)       # (B,out_ch,H,W)
        return out


if __name__ == "__main__":
    x = torch.randn(1, 1, 224, 224)
    model = CEGhostLiteUNetV2(in_ch=1, out_ch=1, base_ch=16)
    y = model(x)
    print("输出 shape:", y.shape)
    print("参数量: {:.3f} M".format(sum(p.numel() for p in model.parameters()) / 1e6))
