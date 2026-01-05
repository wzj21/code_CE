# -*- coding: utf-8 -*-
"""
8_train_multimodal.py

多模态 2D + 3D + Radiomics 模型训练脚本。

依赖：
    - 模型结构定义在 multimodal_model.py 中：
        ResNet3DEncoder, MobileNetV2Backbone, AttentionPooling, MultiModalFusionNet

数据路径约定：
    E:\CEfenxing\raw\
        3D\meta.csv                           # data_id, roi_path, label
        2D\dataset\train_slices.csv           # image_path, label, ID, slice_idx, best_z
        radiomics\radiomics_features.csv      # ID + 各种 radiomics 特征

输出：
    E:\CEfenxing\raw\multimodal_outputs\
        best_multimodal_2d3d_radio.pth
        train_log_multimodal.txt
        metrics_multimodal_test.csv
        confusion_matrix_multimodal_test.csv
        multimodal_id_split.csv
"""

import os
import random
from typing import List, Dict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ====== 这里直接从 multimodal_model.py import 我们的多模态网络 ======
from multimodal_fusion import MultiModalFusionNet

# ==================== 全局配置 ====================

DATA_ROOT = r"E:\CEfenxing\raw"
META_3D_CSV = os.path.join(DATA_ROOT, "3D", "meta.csv")
SLICES_2D_CSV = os.path.join(DATA_ROOT, "2D", "dataset", "train_slices.csv")
RADIO_CSV = os.path.join(DATA_ROOT, "radiomics", "radiomics_features.csv")

OUTPUT_DIR = os.path.join(DATA_ROOT, "multimodal_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "best_multimodal_2d3d_radio.pth")
SPLIT_CSV = os.path.join(OUTPUT_DIR, "multimodal_id_split.csv")

NUM_CLASSES = 5
N_SLICES_2D = 9
IMG_SIZE_2D = 224

BATCH_SIZE = 2
NUM_EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 8

SEED = 42
NUM_WORKERS = 0  # Spyder + Windows 建议设为 0，避免多进程问题


# ==================== 工具函数 ====================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print("[INFO] 使用设备: cuda")
        print("       GPU:", torch.cuda.get_device_name(0))
    else:
        dev = torch.device("cpu")
        print("[INFO] 使用设备: cpu")
    return dev


def canonical_id(raw_id: str) -> str:
    """
    将各种形式的 ID（带路径、带扩展名）统一成类似：
        CEA100_image
    """
    s = str(raw_id)
    s = s.replace("\\", "/")
    s = os.path.basename(s)

    for ext in [".nii.gz", ".nii", ".npy", ".png", ".jpg", ".jpeg"]:
        if s.endswith(ext):
            s = s[: -len(ext)]
    return s


def load_3d_roi(roi_path: str) -> np.ndarray:
    """
    加载 3D ROI .npy，转成 (1, D, H, W)，并做简单 z-score 归一化。
    """
    arr = np.load(roi_path).astype(np.float32)

    if arr.ndim == 3:
        # 假定原始是 (H, W, D) -> (1, D, H, W)
        arr = np.transpose(arr, (2, 0, 1))  # D, H, W
        arr = arr[None, ...]                # 1, D, H, W
    elif arr.ndim == 4:
        # 可能是 (C, H, W, D) 或 (H, W, D, C)
        if arr.shape[0] <= 3:
            arr = np.transpose(arr, (0, 3, 1, 2))  # (C, D, H, W)
        else:
            arr = np.transpose(arr, (3, 2, 0, 1))  # (C, D, H, W)
    else:
        raise ValueError(f"不支持的 3D ROI 形状: {arr.shape}")

    mean = arr.mean()
    std = arr.std()
    if std < 1e-6:
        std = 1.0
    arr = (arr - mean) / std

    return arr


# ==================== 数据集定义 ====================

class MultiModalDataset(Dataset):
    """
    一个样本 = 一个患者：
      - 3D:  (1, D, H, W)
      - 2D:  N 张切片，(N, 3, H, W)
      - Radiomics: 向量 (F,)
    """

    def __init__(
        self,
        ids: List[str],
        df_meta3d: pd.DataFrame,
        df_slices2d: pd.DataFrame,
        radio_feats: Dict[str, np.ndarray],
        transform_2d,
        n_slices_2d: int = 9,
    ):
        super().__init__()
        self.ids = list(ids)
        self.df_meta3d = df_meta3d
        self.df_slices2d = df_slices2d
        self.radio_feats = radio_feats
        self.transform_2d = transform_2d
        self.n_slices_2d = n_slices_2d

    def __len__(self):
        return len(self.ids)

    def _select_slices_for_patient(self, sub_df: pd.DataFrame) -> List[str]:
        """
        根据 slice_idx，从中心向两侧优先选 N_SLICES_2D 张切片，不足则重复。
        """
        paths = sub_df["slice_path"].tolist()
        slice_idxs = sub_df["slice_idx"].tolist()

        if len(paths) == 0:
            raise RuntimeError("该病人没有 2D 切片。")

        if len(paths) >= self.n_slices_2d:
            indices = np.argsort(slice_idxs)
            center_idx = indices[len(indices) // 2]
            center_slice = slice_idxs[center_idx]

            half = self.n_slices_2d // 2
            candidates = []
            for offset in range(-half, half + 1):
                s_idx = center_slice + offset
                if s_idx in slice_idxs:
                    i = slice_idxs.index(s_idx)
                    candidates.append(paths[i])

            if len(candidates) >= self.n_slices_2d:
                chosen = candidates[: self.n_slices_2d]
            else:
                remain = self.n_slices_2d - len(candidates)
                others = list(set(paths) - set(candidates))
                if len(others) > 0:
                    extra = random.choices(others, k=remain)
                    chosen = candidates + extra
                else:
                    extra = random.choices(paths, k=remain)
                    chosen = candidates + extra
        else:
            chosen = paths.copy()
            while len(chosen) < self.n_slices_2d:
                chosen.append(random.choice(paths))

        return chosen

    def __getitem__(self, idx):
        pid = self.ids[idx]

        # -------- 3D 部分 --------
        row3d = self.df_meta3d[self.df_meta3d["pid"] == pid].iloc[0]
        roi_path = row3d["roi_path"]
        label = int(row3d["label"])

        vol3d = load_3d_roi(roi_path)
        vol3d = torch.from_numpy(vol3d)  # (1, D, H, W)

        # -------- 2D 部分 --------
        sub2d = self.df_slices2d[self.df_slices2d["pid"] == pid]
        if len(sub2d) == 0:
            raise RuntimeError(f"病人 {pid} 在 2D 切片表中不存在。")

        chosen_paths = self._select_slices_for_patient(sub2d)

        imgs = []
        for p in chosen_paths:
            img = Image.open(p).convert("RGB")
            img = self.transform_2d(img)
            imgs.append(img)
        imgs_2d = torch.stack(imgs, dim=0)  # (N, 3, H, W)

        # -------- Radiomics 部分 --------
        if pid not in self.radio_feats:
            raise RuntimeError(f"病人 {pid} 在 Radiomics 特征中不存在。")
        radio = torch.from_numpy(self.radio_feats[pid])  # (F,)

        label_t = torch.tensor(label, dtype=torch.long)

        return vol3d, imgs_2d, radio, label_t, pid


# ==================== 构建 DataLoader ====================

def build_datasets_and_loaders():
    # 1) 读取 3D meta
    if not os.path.exists(META_3D_CSV):
        raise FileNotFoundError(f"找不到 3D meta.csv: {META_3D_CSV}")
    df3d = pd.read_csv(META_3D_CSV)
    print("[INFO] 3D meta.csv 列名:", list(df3d.columns))

    if "data_id" not in df3d.columns or "roi_path" not in df3d.columns:
        raise ValueError("3D meta.csv 必须包含 'data_id', 'roi_path' 列。")
    if "label" not in df3d.columns:
        raise ValueError("3D meta.csv 必须包含 'label' 列。")

    df3d["pid"] = df3d["data_id"].apply(canonical_id)

    # 2) 读取 2D 切片
    if not os.path.exists(SLICES_2D_CSV):
        raise FileNotFoundError(f"找不到 2D train_slices.csv: {SLICES_2D_CSV}")
    df2d = pd.read_csv(SLICES_2D_CSV)
    print("[INFO] 2D train_slices.csv 列名:", list(df2d.columns))

    # 你的 CSV 示例里叫 image_path，这里统一改成 slice_path
    if "slice_path" not in df2d.columns and "image_path" in df2d.columns:
        df2d = df2d.rename(columns={"image_path": "slice_path"})

    required_2d = ["slice_path", "ID", "slice_idx"]
    for c in required_2d:
        if c not in df2d.columns:
            raise ValueError(f"2D train_slices.csv 缺少必要列: {c}")

    df2d["pid"] = df2d["ID"].apply(canonical_id)

    # 3) Radiomics
    if not os.path.exists(RADIO_CSV):
        raise FileNotFoundError(f"找不到 Radiomics CSV: {RADIO_CSV}")
    dfr = pd.read_csv(RADIO_CSV)
    print("[INFO] radiomics_features.csv 列名示例:", list(dfr.columns)[:10])

    if "ID" not in dfr.columns:
        raise ValueError("radiomics_features.csv 必须包含 'ID' 列。")

    dfr["pid"] = dfr["ID"].apply(canonical_id)

    # 只保留三种模态都存在的病人
    ids_3d = set(df3d["pid"].unique())
    ids_2d = set(df2d["pid"].unique())
    ids_r = set(dfr["pid"].unique())

    common_ids = sorted(list(ids_3d & ids_2d & ids_r))
    print(f"[INFO] 共有病人数量 (3D ∩ 2D ∩ Radiomics): {len(common_ids)}")

    if len(common_ids) < 10:
        print("[WARN] 共同病人数量很少，可能数据对不齐，请检查。")

    # Radiomics 特征列（去掉 ID/pid/diagnostics 等）
    feature_cols = [
        c
        for c in dfr.columns
        if c not in ["ID", "label", "pid"] and not c.startswith("diagnostics_")
    ]
    print(f"[INFO] Radiomics 特征维数: {len(feature_cols)}")

    radio_all = dfr.set_index("pid")[feature_cols]

    # 病人级划分 train/val/test 6:2:2
    all_ids = np.array(common_ids)
    n_total = len(all_ids)
    idx = np.arange(n_total)
    np.random.shuffle(idx)

    n_train = int(n_total * 0.6)
    n_val = int(n_total * 0.2)
    train_ids = all_ids[idx[:n_train]]
    val_ids = all_ids[idx[n_train : n_train + n_val]]
    test_ids = all_ids[idx[n_train + n_val :]]

    print(
        f"[INFO] 划分: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}"
    )

    # Radiomics 标准化
    radio_train = radio_all.loc[train_ids]
    mean = radio_train.mean(axis=0)
    std = radio_train.std(axis=0).replace(0, 1.0)
    radio_norm = (radio_all - mean) / std

    radio_dict = {
        pid: radio_norm.loc[pid].astype(np.float32).values for pid in radio_norm.index
    }

    # 2D 图像增强
    train_transform_2d = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE_2D, IMG_SIZE_2D)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    valtest_transform_2d = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE_2D, IMG_SIZE_2D)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    # Dataset & DataLoader
    train_ds = MultiModalDataset(
        ids=train_ids,
        df_meta3d=df3d,
        df_slices2d=df2d,
        radio_feats=radio_dict,
        transform_2d=train_transform_2d,
        n_slices_2d=N_SLICES_2D,
    )
    val_ds = MultiModalDataset(
        ids=val_ids,
        df_meta3d=df3d,
        df_slices2d=df2d,
        radio_feats=radio_dict,
        transform_2d=valtest_transform_2d,
        n_slices_2d=N_SLICES_2D,
    )
    test_ds = MultiModalDataset(
        ids=test_ids,
        df_meta3d=df3d,
        df_slices2d=df2d,
        radio_feats=radio_dict,
        transform_2d=valtest_transform_2d,
        n_slices_2d=N_SLICES_2D,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # 保存划分信息
    split_df = pd.DataFrame(
        {
            "pid": list(all_ids),
            "split": [
                "train" if pid in train_ids else "val" if pid in val_ids else "test"
                for pid in all_ids
            ],
        }
    )
    split_df.to_csv(SPLIT_CSV, index=False, encoding="utf-8-sig")
    print(f"[INFO] 病人划分信息已保存到: {SPLIT_CSV}")

    return train_loader, val_loader, test_loader, len(feature_cols)


# ==================== 训练与评估 ====================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for vol3d, imgs2d, radio, labels, _ in loader:
        vol3d = vol3d.to(device, non_blocking=True)
        imgs2d = imgs2d.to(device, non_blocking=True)
        radio = radio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits, _ = model(vol3d, imgs2d, radio)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_name: str = "val",
    save_reports: bool = False,
):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_labels = []
    all_preds = []

    for vol3d, imgs2d, radio, labels, _ in loader:
        vol3d = vol3d.to(device, non_blocking=True)
        imgs2d = imgs2d.to(device, non_blocking=True)
        radio = radio.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits, _ = model(vol3d, imgs2d, radio)
        loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = torch.argmax(logits, dim=1)

        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)

    print(
        f"[{split_name}] Loss={avg_loss:.4f}, Acc={avg_acc:.4f} "
        f"({total_correct}/{total_samples})"
    )

    if save_reports:
        report = classification_report(
            all_labels,
            all_preds,
            labels=list(range(NUM_CLASSES)),
            output_dict=True,
            digits=4,
        )
        acc = accuracy_score(all_labels, all_preds)
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))

        report_df = pd.DataFrame(report).T
        report_df.loc["accuracy", "precision"] = acc

        metrics_csv = os.path.join(
            OUTPUT_DIR, f"metrics_multimodal_{split_name}.csv"
        )
        report_df.to_csv(metrics_csv, encoding="utf-8-sig")
        print(f"[INFO] 分类指标已保存到: {metrics_csv}")

        cm_df = pd.DataFrame(cm)
        cm_csv = os.path.join(
            OUTPUT_DIR, f"confusion_matrix_multimodal_{split_name}.csv"
        )
        cm_df.to_csv(cm_csv, encoding="utf-8-sig", index=False)
        print(f"[INFO] 混淆矩阵已保存到: {cm_csv}")

    return avg_loss, avg_acc


# ==================== 主入口 ====================

def main():
    set_seed(SEED)
    device = get_device()

    print("\n[STEP] 构建数据集和 DataLoader ...")
    train_loader, val_loader, test_loader, radio_dim = build_datasets_and_loaders()
    print(f"[INFO] Radiomics 维数 = {radio_dim}")

    print("\n[STEP] 构建多模态网络 ...")
    model = MultiModalFusionNet(
        num_classes=NUM_CLASSES,
        radio_in_dim=radio_dim,
        n_slices_2d=N_SLICES_2D,
        backbone3d_out=256,
        backbone2d_out=256,
        lstm_hidden_dim=256,
    ).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )

    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0

    log_path = os.path.join(OUTPUT_DIR, "train_log_multimodal.txt")
    with open(log_path, "w", encoding="utf-8") as f_log:
        f_log.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

    print("\n[STEP] 开始训练 ...")
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n======== Epoch {epoch}/{NUM_EPOCHS} ========")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device
        )
        print(
            f"[Train] Loss={train_loss:.4f}, Acc={train_acc:.4f}"
        )

        val_loss, val_acc = evaluate(
            model, val_loader, device, split_name="val", save_reports=False
        )

        scheduler.step(val_loss)

        with open(log_path, "a", encoding="utf-8") as f_log:
            f_log.write(
                f"{epoch},{train_loss:.6f},{train_acc:.6f},"
                f"{val_loss:.6f},{val_acc:.6f}\n"
            )

        # 早停 & 保存最优
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(
                f"[INFO] 验证集精度提高，保存当前最优模型到: {BEST_MODEL_PATH}"
            )
        else:
            epochs_no_improve += 1
            print(
                f"[INFO] 验证集精度未提升，连续未提升 epoch 数: "
                f"{epochs_no_improve}/{PATIENCE}"
            )
            if epochs_no_improve >= PATIENCE:
                print("[INFO] 触发早停，结束训练。")
                break

    print(
        f"\n[INFO] 训练结束。最优验证集精度 = {best_val_acc:.4f} (epoch {best_epoch})"
    )

    # 最优模型在测试集评估
    if os.path.exists(BEST_MODEL_PATH):
        print(f"\n[STEP] 加载最优模型权重: {BEST_MODEL_PATH}")
        state = torch.load(BEST_MODEL_PATH, map_location=device)
        model.load_state_dict(state)

        print("[STEP] 在测试集上评估最优模型 ...")
        test_loss, test_acc = evaluate(
            model, test_loader, device, split_name="test", save_reports=True
        )
        print(
            f"[RESULT] Test Loss={test_loss:.4f}, Test Acc={test_acc:.4f}"
        )
    else:
        print("[WARN] 未找到最优模型权重文件，无法在测试集上评估。")


if __name__ == "__main__":
    main()
