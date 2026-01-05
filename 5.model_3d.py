import os
import torch
import torch.nn as nn

# MedicalNet 预训练权重路径（请确保文件存在）
MEDICALNET_CKPT = r"E:\CEfenxing\raw\3D\weights\resnet_18_23dataset.pth"


# ====================== 注意力模块：3D SE Block ======================

class SEBlock3D(nn.Module):
    """
    3D Squeeze-and-Excitation 注意力：
    - 对每个通道做全局平均池化
    - 两层全连接做通道注意力
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)   # 输出 (B, C, 1,1,1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, d, h, w = x.shape
        # 全局池化 -> (B, C)
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        # 通道加权
        return x * y


# ====================== ResNet 基本残差块（带 SE） ======================

class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None,
                 use_se=True, reduction=16):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm3d(planes)

        self.downsample = downsample
        self.use_se = use_se
        self.se = SEBlock3D(planes, reduction) if use_se else None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 通道注意力
        if self.se is not None:
            out = self.se(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ====================== 3D ResNet 主体（18 层） ======================

class ResNet3D(nn.Module):
    """
    3D ResNet-18 结构：
    layers = [2, 2, 2, 2]
    """
    def __init__(self, block, layers, num_classes=1000,
                 use_se=True, reduction=16):
        super().__init__()
        self.in_planes = 64
        self.use_se = use_se
        self.reduction = reduction

        # MedicalNet 的 3D-ResNet：输入单通道，7x7x7，stride=2
        self.conv1 = nn.Conv3d(
            1,     # 单通道 CT
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(
            kernel_size=3,
            stride=2,
            padding=1,
        )

        # 四个 stage：64, 128, 256, 512
        self.layer1 = self._make_layer(block, 64,  layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _init_weights(self):
        """
        安全的权重初始化：只有在 bias / weight 存在时才初始化，
        避免对 None 调用 zeros_ 之类导致报错。
        """
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight,
                                        mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, (nn.BatchNorm3d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _make_layer(self, block, planes, blocks, stride=1):
        """
        block: BasicBlock3D
        planes: 输出通道
        blocks: 当前 stage 的 block 数量
        stride: 第一个 block 的 stride
        """
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.in_planes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm3d(planes * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.in_planes,
                planes,
                stride=stride,
                downsample=downsample,
                use_se=self.use_se,
                reduction=self.reduction,
            )
        )
        self.in_planes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(
                block(
                    self.in_planes,
                    planes,
                    stride=1,
                    downsample=None,
                    use_se=self.use_se,
                    reduction=self.reduction,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, 1, D, H, W)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)       # (B, C, 1,1,1)
        x = torch.flatten(x, 1)   # (B, C)
        x = self.fc(x)            # (B, num_classes)
        return x


def resnet18_3d(num_classes=5, use_se=True, reduction=16):
    """
    ResNet-18: layers = [2, 2, 2, 2]
    """
    return ResNet3D(
        BasicBlock3D,
        [2, 2, 2, 2],
        num_classes=num_classes,
        use_se=use_se,
        reduction=reduction,
    )


# ====================== 对外接口：Liver3DModel ======================

class Liver3DModel(nn.Module):
    """
    给训练脚本用的统一接口：

    Liver3DModel(
        num_classes=5,
        pretrained=True,
    )

    - 使用 3D ResNet-18 backbone（医学影像预训练）
    - 在每个残差块中加入 3D SE 通道注意力
    """
    def __init__(self,
                 num_classes: int = 5,
                 pretrained: bool = True,
                 use_se: bool = True,
                 reduction: int = 16):
        super().__init__()
        self.backbone = resnet18_3d(
            num_classes=num_classes,
            use_se=use_se,
            reduction=reduction,
        )

        if pretrained:
            self._load_medicalnet_weights(MEDICALNET_CKPT)

    def _load_medicalnet_weights(self, ckpt_path: str):
        if not os.path.exists(ckpt_path):
            print(f"[WARN] 未找到 MedicalNet ResNet18 预训练权重：{ckpt_path}")
            print("[WARN] 将使用随机初始化权重训练。")
            return

        print(f"[INFO] 从 MedicalNet 权重加载预训练参数：{ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu")

        # 有些 ckpt 是 {'state_dict': ...}
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # 去掉 'module.' 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                k = k[len("module."):]
            new_state_dict[k] = v

        model_dict = self.backbone.state_dict()
        matched, skipped = 0, 0

        for k, v in new_state_dict.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                model_dict[k] = v
                matched += 1
            else:
                skipped += 1

        self.backbone.load_state_dict(model_dict)
        print(f"[INFO] 预训练参数加载完成：匹配 {matched} 个，跳过 {skipped} 个（包括最后分类层和 SE 模块等）")

    def forward(self, x):
        # x: (B, 1, D, H, W)
        return self.backbone(x)
