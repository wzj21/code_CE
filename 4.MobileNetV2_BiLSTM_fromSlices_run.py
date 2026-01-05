import os
import random
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


# ==================== 1. 屏蔽不必要警告 ====================
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==================== 2. 全局超参数 ====================
DATASET_ROOT = r"E:\CEfenxing\raw\2D\dataset"
CSV_PATH = os.path.join(DATASET_ROOT, "train_slices.csv")

OUTPUT_DIR = r"E:\CEfenxing\raw\2D\train_outputs_mobilenetv2_bilstm_from_slices_tuned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_CLASSES = 5
MAX_SLICES = 9          # 每个病人最多使用的切片数

IMG_SIZE = 224

BATCH_SIZE = 16
NUM_EPOCHS = 50         # 调低一点，避免无意义长时间过拟合

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 5.0    # 梯度裁剪

BACKBONE_DROPOUT = 0.4  # CNN 输出后的 dropout
LSTM_HIDDEN = 256
LSTM_LAYERS = 1
LSTM_DROPOUT = 0.5
ATTN_DROPOUT = 0.2

NUM_WORKERS = 0         # Spyder 下建议 0，避免多进程问题
SEED = 42


# ==================== 3. 工具函数 ====================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print("Using device: cuda")
        print("GPU 名称:", torch.cuda.get_device_name(0))
    else:
        dev = torch.device("cpu")
        print("Using device: cpu")
    return dev


# ==================== 4. Dataset：从切片到患者级 ====================
class PatientSliceDataset(Dataset):
    """
    每个样本 = 一个患者
    内部自动采样 / 填充 MAX_SLICES 张切片构成序列
    """

    def __init__(
        self,
        df: pd.DataFrame,
        patient_ids,
        transform=None,
        max_slices: int = 9,
        image_base_dir: str = "",
    ):
        super().__init__()
        self.df = df
        self.patient_ids = list(patient_ids)
        self.transform = transform
        self.max_slices = max_slices
        self.image_base_dir = image_base_dir

        # 过滤掉没有切片的病人
        valid_patients = []
        for pid in self.patient_ids:
            sub = self.df[self.df["patient_id"] == pid]
            if len(sub) > 0:
                valid_patients.append(pid)
        if len(valid_patients) < len(self.patient_ids):
            print(
                f"警告: 有 {len(self.patient_ids) - len(valid_patients)} 个 patient_id 没有任何切片，被自动忽略。"
            )
        self.patient_ids = valid_patients

        # 病人级 label（多数投票）
        self.patient2label = {}
        for pid in self.patient_ids:
            labels = self.df.loc[self.df["patient_id"] == pid, "label"].values
            if len(labels) == 0:
                continue
            majority_label = Counter(labels).most_common(1)[0][0]
            self.patient2label[pid] = int(majority_label)

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        sub = self.df[self.df["patient_id"] == pid]

        slice_paths = sub["slice_path"].tolist()
        slice_indices = sub["slice_idx"].tolist()

        # 中心切片 + 周围补齐
        if len(slice_paths) >= self.max_slices:
            indices = np.argsort(slice_indices)
            selected_idx = indices[len(indices) // 2]
            center_slice = slice_indices[selected_idx]
            half = self.max_slices // 2
            candidates = []
            for offset in range(-half, half + 1):
                s = center_slice + offset
                if s in slice_indices:
                    i = slice_indices.index(s)
                    candidates.append(slice_paths[i])
            if len(candidates) >= self.max_slices:
                chosen = candidates[: self.max_slices]
            else:
                remain = self.max_slices - len(candidates)
                others = list(set(slice_paths) - set(candidates))
                if len(others) > 0:
                    extra = random.choices(others, k=remain)
                    chosen = candidates + extra
                else:
                    extra = random.choices(slice_paths, k=remain)
                    chosen = candidates + extra
        else:
            # 不足就随机重复补齐
            chosen = slice_paths.copy()
            while len(chosen) < self.max_slices:
                chosen.append(random.choice(slice_paths))

        images = []
        for p in chosen:
            if self.image_base_dir and not os.path.isabs(p):
                img_path = os.path.join(self.image_base_dir, p)
            else:
                img_path = p
            img = Image.open(img_path).convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            images.append(img)

        # (N, 3, H, W)
        imgs_tensor = torch.stack(images, dim=0)
        label = self.patient2label[pid]
        label = torch.tensor(label, dtype=torch.long)

        # 返回切片序列 + 病人级 label + patient_id
        return imgs_tensor, label, pid


# ==================== 5. MobileNetV2 + BiLSTM + Attention ====================
class MobileNetV2Backbone(nn.Module):
    def __init__(
        self,
        out_dim: int = 256,
        pretrained: bool = True,
        dropout: float = 0.4,
        freeze_features: bool = True,
    ):
        super().__init__()
        print(
            f"构建 MobileNetV2Backbone: out_dim={out_dim}, pretrained={pretrained}, "
            f"dropout={dropout}, freeze_features={freeze_features}"
        )
        self.out_dim = out_dim

        backbone = models.mobilenet_v2(pretrained=pretrained)
        self.features = backbone.features

        # 冻结 CNN 主干，降低过拟合风险
        if freeze_features:
            for p in self.features.parameters():
                p.requires_grad = False
            print("-> 冻结 MobileNetV2 backbone 参数，只训练 BiLSTM+注意力头部。")

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.in_features = backbone.last_channel

        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.in_features, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.proj(x)
        return x  # (B, out_dim)


class AttentionPooling(nn.Module):
    def __init__(self, input_dim: int, attn_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, attn_dim)
        self.fc2 = nn.Linear(attn_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: (B, T, C)
        h = torch.tanh(self.fc1(x))
        h = self.dropout(h)
        scores = self.fc2(h).squeeze(-1)  # (B, T)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)  # (B, T)
        out = torch.bmm(attn.unsqueeze(1), x).squeeze(1)  # (B, C)
        return out, attn


class MobileNetV2SeqBiLSTMAtt(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        max_slices: int = 9,
        backbone_out_dim: int = 256,
        lstm_hidden_dim: int = 256,
        lstm_num_layers: int = 1,
        backbone_dropout: float = 0.4,
        lstm_dropout: float = 0.5,
        attn_dropout: float = 0.2,
        freeze_backbone_features: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.max_slices = max_slices

        self.backbone = MobileNetV2Backbone(
            out_dim=backbone_out_dim,
            pretrained=True,
            dropout=backbone_dropout,
            freeze_features=freeze_backbone_features,
        )

        self.lstm = nn.LSTM(
            input_size=backbone_out_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=True,
        )
        lstm_out_dim = lstm_hidden_dim * 2

        self.attn_pool = AttentionPooling(
            input_dim=lstm_out_dim,
            attn_dim=lstm_hidden_dim,
            dropout=attn_dropout,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(lstm_out_dim, num_classes),
        )

    def forward(self, x):
        """
        x: (B, N, 3, H, W)  N 为切片数
        """
        B, N, C, H, W = x.shape
        x = x.view(B * N, C, H, W)

        # 单片特征
        feat = self.backbone(x)            # (B*N, F)
        feat = feat.view(B, N, -1)         # (B, N, F)

        # BiLSTM 序列建模
        lstm_out, _ = self.lstm(feat)      # (B, N, 2*hidden)

        # 注意力池化到患者级
        bag_repr, attn = self.attn_pool(lstm_out, mask=None)  # (B, 2*hidden)

        logits = self.classifier(bag_repr)  # (B, num_classes)
        return logits, attn


# ==================== 6. 训练与验证函数 ====================
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels, _ in dataloader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs, attn = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()

        # 梯度裁剪
        if GRAD_CLIP_NORM is not None and GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)

        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels, _ in dataloader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        outputs, attn = model(imgs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


# ==================== 7. 主训练流程 ====================
def main():
    set_seed(SEED)
    device = get_device()

    # 1) 读 CSV
    df = pd.read_csv(CSV_PATH)
    print("CSV 列名:", list(df.columns))

    # 列名兼容
    if "ID" in df.columns and "patient_id" not in df.columns:
        print("检测到患者列 'ID'，将重命名为 'patient_id'")
        df = df.rename(columns={"ID": "patient_id"})
    if "image_path" in df.columns and "slice_path" not in df.columns:
        print("检测到切片路径列 'image_path'，将重命名为 'slice_path'")
        df = df.rename(columns={"image_path": "slice_path"})

    required_cols = ["patient_id", "slice_path", "label"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"CSV 缺少必要列: {c}")

    if "slice_idx" not in df.columns:
        print("CSV 中没有 slice_idx 列，将根据 groupby.cumcount() 自动生成。")
        df["slice_idx"] = df.groupby("patient_id").cumcount()
    if "best_z" not in df.columns:
        df["best_z"] = 0  # 占位

    unique_global_labels = np.sort(df["label"].unique())
    print("CSV 中所有标签种类:", unique_global_labels)

    # 2) 统计病人级 label 分布（用于 class weight）
    patients_df = df[["patient_id", "label"]].drop_duplicates()
    unique_patients = patients_df["patient_id"].unique()
    print("总患者数:", len(unique_patients))

    patient_class_counts = np.zeros(NUM_CLASSES, dtype=int)
    for _, row in patients_df.iterrows():
        lab = int(row["label"])
        if 0 <= lab < NUM_CLASSES:
            patient_class_counts[lab] += 1
    print("全部患者类别统计（按 label 0~4）:", patient_class_counts)

    # 3) 按病人划分 6:2:2
    num_patients = len(unique_patients)
    idx = np.arange(num_patients)
    np.random.shuffle(idx)

    n_train = int(num_patients * 0.6)
    n_val = int(num_patients * 0.2)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    train_pids = unique_patients[train_idx]
    val_pids = unique_patients[val_idx]
    test_pids = unique_patients[test_idx]

    print(
        f"总患者数: {num_patients}, 训练: {len(train_pids)}, 验证: {len(val_pids)}, 测试: {len(test_pids)}"
    )

    # 训练集病人类别数
    train_patients_df = patients_df[patients_df["patient_id"].isin(train_pids)]
    train_class_counts = np.zeros(NUM_CLASSES, dtype=int)
    for _, row in train_patients_df.iterrows():
        lab = int(row["label"])
        if 0 <= lab < NUM_CLASSES:
            train_class_counts[lab] += 1
    print("训练集患者类别数:", train_class_counts)

    # 4) 类别权重（病人级）
    class_weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for i in range(NUM_CLASSES):
        if train_class_counts[i] > 0:
            class_weights[i] = train_class_counts.sum() / train_class_counts[i]
        else:
            class_weights[i] = 0.0
    if class_weights.sum() > 0:
        class_weights = class_weights / class_weights.mean()
    print("class_weights:", class_weights)

    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    # 5) 根据病人划分原始切片 DataFrame
    train_df = df[df["patient_id"].isin(train_pids)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_pids)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_pids)].reset_index(drop=True)

    print(
        f"train_df: {len(train_df)} slices, val_df: {len(val_df)} slices, test_df: {len(test_df)} slices"
    )

    # 6) 图像增强
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    val_test_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    # 7) 构建 Dataset / DataLoader
    train_dataset = PatientSliceDataset(
        df=train_df,
        patient_ids=train_pids,
        transform=train_transform,
        max_slices=MAX_SLICES,
        image_base_dir=DATASET_ROOT,
    )
    val_dataset = PatientSliceDataset(
        df=val_df,
        patient_ids=val_pids,
        transform=val_test_transform,
        max_slices=MAX_SLICES,
        image_base_dir=DATASET_ROOT,
    )
    test_dataset = PatientSliceDataset(
        df=test_df,
        patient_ids=test_pids,
        transform=val_test_transform,
        max_slices=MAX_SLICES,
        image_base_dir=DATASET_ROOT,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # 8) 构建模型
    model = MobileNetV2SeqBiLSTMAtt(
        num_classes=NUM_CLASSES,
        max_slices=MAX_SLICES,
        backbone_out_dim=256,
        lstm_hidden_dim=LSTM_HIDDEN,
        lstm_num_layers=LSTM_LAYERS,
        backbone_dropout=BACKBONE_DROPOUT,
        lstm_dropout=LSTM_DROPOUT,
        attn_dropout=ATTN_DROPOUT,
        freeze_backbone_features=True,  # 关键：冻结 CNN 主干
    ).to(device)

    # 9) 损失函数（带 label smoothing 尝试）
    try:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights_t, label_smoothing=0.1
        )
        print("使用带 label_smoothing 的 CrossEntropyLoss(smoothing=0.1)")
    except TypeError:
        criterion = nn.CrossEntropyLoss(weight=class_weights_t)
        print("当前 PyTorch 不支持 label_smoothing=参数，使用普通 CrossEntropyLoss。")

    # 10) 优化器 + 学习率调度
    optimizer = optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        verbose=True,
        min_lr=1e-6,
    )

    best_val_acc = 0.0
    best_model_path = os.path.join(
        OUTPUT_DIR, "best_mobilenetv2_bilstm_from_slices_tuned.pth"
    )

    log_path = os.path.join(
        OUTPUT_DIR, "train_log_mobilenetv2_bilstm_from_slices_tuned.csv"
    )
    log_records = []

    # 11) 训练循环
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        # 根据验证集 loss 自动调节学习率
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}  "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {current_lr:.1e}"
        )

        log_records.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
            }
        )

        # 保存最优验证精度模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(
                f"  -> 保存当前最优模型到 {best_model_path} (Val Acc={best_val_acc:.4f})"
            )

    # 保存日志
    log_df = pd.DataFrame(log_records)
    log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
    print("训练日志已保存到:", log_path)

    # 12) 用最优模型在测试集评估
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[Test] Loss: {test_loss:.4f} | Acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
