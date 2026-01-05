# E:\CEfenxing\raw\3D\code\4_train.py
# 功能：
#   1. 读取 meta.csv
#   2. 标签映射到 0~C-1，保存 label_mapping.json
#   3. 按 6:2:2 进行 train/val/test 划分，保存 meta_split.csv
#   4. 使用 MedicalNet ResNet18 + SE 注意力 3D 模型训练
#   5. 在测试集上用最佳验证模型进行评估

import os
import json
import importlib.util

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# ================= 固定路径 =================
META_CSV = r"E:\CEfenxing\raw\3D\meta.csv"           # 1_crop_roi.py 生成的
SPLIT_CSV = r"E:\CEfenxing\raw\3D\meta_split.csv"    # 本脚本会写出
LABEL_MAPPING_JSON = r"E:\CEfenxing\raw\3D\label_mapping.json"
WEIGHTS_DIR = r"E:\CEfenxing\raw\3D\weights"
os.makedirs(WEIGHTS_DIR, exist_ok=True)

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))


# ================ 工具：加载同目录其他脚本 ================
def load_module(module_name, filename):
    """
    从当前 code 目录加载指定脚本为模块
    （因为文件名以数字开头，不能直接 import）
    """
    path = os.path.join(SCRIPTS_DIR, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 加载数据集定义 & 模型定义
dataset_module = load_module("dataset_module", "2_dataset.py")
model_module = load_module("model_module", "3_model_3d.py")

LiverLesionDataset = dataset_module.LiverLesionDataset
RandomFlip3D = dataset_module.RandomFlip3D
Liver3DModel = model_module.Liver3DModel


# ================ 一些小工具 ================
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_label_mapping(df: pd.DataFrame):
    """
    把原始标签值（df['label']，可能是 0~4 或 1~5）映射到 0~C-1
    并保存到 label_mapping.json，方便推理时还原。
    """
    unique_labels = sorted(df["label"].unique().tolist())
    label2idx = {int(l): int(i) for i, l in enumerate(unique_labels)}
    idx2label = {int(i): int(l) for l, i in label2idx.items()}

    mapping = {
        "label2idx": label2idx,
        "idx2label": idx2label,
    }
    with open(LABEL_MAPPING_JSON, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    df_new = df.copy()
    df_new["label_idx"] = df_new["label"].map(label2idx)

    print("[INFO] 原始标签 -> 训练标签索引 映射：", label2idx)
    return df_new, label2idx, idx2label


def split_dataset(df_with_idx: pd.DataFrame):
    """
    按 6:2:2（train:val:test）分层划分，并写入 meta_split.csv
    新增字段:
      - label_idx: 0~C-1
      - split: 'train' / 'val' / 'test'
    """
    df = df_with_idx

    train_df, temp_df = train_test_split(
        df,
        test_size=0.4,                   # 0.6 : 0.4
        stratify=df["label_idx"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,                   # 0.4 -> 0.2 : 0.2
        stratify=temp_df["label_idx"],
        random_state=42,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    df_split = pd.concat([train_df, val_df, test_df], ignore_index=True)
    df_split.to_csv(SPLIT_CSV, index=False, encoding="utf-8-sig")

    print(f"[INFO] 数据划分完成：Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"[INFO] 详细划分信息已保存到：{SPLIT_CSV}")
    return df_split


def create_dataloaders(df_split: pd.DataFrame,
                       batch_size=2,
                       num_workers=0):
    """
    从带 split 的 DataFrame 创建 train/val/test 的 DataLoader
    """
    train_df = df_split[df_split["split"] == "train"].reset_index(drop=True)
    val_df = df_split[df_split["split"] == "val"].reset_index(drop=True)
    test_df = df_split[df_split["split"] == "test"].reset_index(drop=True)

    train_dataset = LiverLesionDataset(
        train_df,
        label_col="label_idx",
        transform=RandomFlip3D(),    # 训练集增强
    )
    val_dataset = LiverLesionDataset(
        val_df,
        label_col="label_idx",
        transform=None,
    )
    test_dataset = LiverLesionDataset(
        test_df,
        label_col="label_idx",
        transform=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader


# ================ 训练 & 验证 ================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)        # (B,1,D,H,W)
        labels = labels.to(device)        # (B,)

        optimizer.zero_grad()
        outputs = model(inputs)           # (B,num_classes)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / (total + 1e-8)
    epoch_acc = correct / (total + 1e-8)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / (total + 1e-8)
    epoch_acc = correct / (total + 1e-8)
    return epoch_loss, epoch_acc


# ================ 主函数 ================
def main():
    # ---- 超参数 ----
    batch_size = 2         # 显存不够可以改成 1
    num_epochs = 50
    lr = 1e-4
    weight_decay = 1e-5
    seed = 42

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] 使用设备:", device)

    # ---- 读取 meta.csv ----
    df = pd.read_csv(META_CSV)
    print("[INFO] 样本总数:", len(df))

    # ---- 标签映射 & 数据划分 ----
    df_with_idx, label2idx, idx2label = create_label_mapping(df)
    num_classes = len(label2idx)

    df_split = split_dataset(df_with_idx)
    train_loader, val_loader, test_loader = create_dataloaders(
        df_split,
        batch_size=batch_size,
        num_workers=0,   # Spyder 下建议 0，避免多进程问题
    )

    # ---- 模型、loss、优化器 ----
    model = Liver3DModel(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        verbose=True,
    )

    best_val_acc = 0.0
    best_model_path = os.path.join(WEIGHTS_DIR, "best_liver3d.pth")

    # ---- 训练循环 ----
    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step(val_loss)

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f}, acc: {val_acc:.4f}"
        )

        # 保存验证集上效果最好的模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"*** 新的最佳模型 (val_acc={val_acc:.4f}) 已保存到: {best_model_path}")

    # ---- 用最佳模型在测试集上评估 ----
    print("\n[INFO] 训练结束，用验证集最优权重在测试集上评估...")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.to(device)
    model.eval()

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[RESULT] Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
