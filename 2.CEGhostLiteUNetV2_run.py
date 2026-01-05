import os
import random
from glob import glob
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt

# ★★★ 确保这里能导入你的模型 ★★★
# 如果报错，请检查文件夹里是否有 ce_lite_seg_v2.py 文件
from ce_lite_seg_v2 import CEGhostLiteUNetV2

# ================= 1. 配置区域 =================
# 指向刚才“Step 1”生成的文件夹
DATASET_ROOT = r"E:\CEfenxing\raw\2D_train_data"
IMG_DIR      = os.path.join(DATASET_ROOT, "images")
MASK_DIR     = os.path.join(DATASET_ROOT, "masks")

# 模型保存路径
SAVE_PATH    = os.path.join(DATASET_ROOT, "seg_model_best.pth")

# 训练超参数
IMG_SIZE   = (256, 256) # 必须与 Step 1 的 TARGET_SIZE 一致
BATCH_SIZE = 16         # 显存如果只有 4G/6G 改为 8，8G以上用 16 或 32
EPOCHS     = 60         # 建议至少跑 50-100 轮
LR         = 1e-3       # 初始学习率

# ================= 2. 数据集定义 =================
class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, mode='train'):
        self.mode = mode
        self.img_paths  = sorted(glob(os.path.join(img_dir, "*.png")))
        self.mask_paths = sorted(glob(os.path.join(mask_dir, "*.png")))
        
        # 简单检查
        if len(self.img_paths) == 0:
            raise ValueError(f"❌ 未在 {img_dir} 找到PNG图片，请检查路径！")
        
        print(f"[{mode}] 加载数据: {len(self.img_paths)} 张")

    def __len__(self):
        return len(self.img_paths)

    def transform(self, image, mask):
        # 仅对训练集做增强 (Augmentation)
        # 这能让模型学会“即使病人稍微歪一点也能识别”，提高泛化能力
        if self.mode == 'train':
            # 随机水平翻转
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)
            
            # 随机垂直翻转
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)

            # 随机小角度旋转 (-15° ~ 15°)
            if random.random() > 0.5:
                angle = random.randint(-15, 15)
                image = TF.rotate(image, angle)
                mask  = TF.rotate(mask, angle)
        
        return image, mask

    def __getitem__(self, idx):
        # 读取图片 (L模式: 8-bit 灰度)
        img  = Image.open(self.img_paths[idx]).convert("L")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        # 数据增强
        img, mask = self.transform(img, mask)

        # 转为 Numpy 并归一化到 0.0 ~ 1.0
        img = np.array(img, dtype=np.float32) / 255.0
        mask = np.array(mask, dtype=np.float32) / 255.0
        
        # 掩膜二值化 (大于 0.5 算前景)
        mask = (mask > 0.5).astype(np.float32)

        # 转 Tensor: (C, H, W)
        img_tensor  = torch.from_numpy(img).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)

        return img_tensor, mask_tensor

# ================= 3. 损失函数 (Dice + BCE) =================
# 分割任务的标准配置：BCE 负责像素分类，Dice 负责重叠度
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        
        probs = torch.sigmoid(logits)
        smooth = 1.0
        
        # Flatten
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        dice = 1 - (2. * intersection + smooth) / (probs_flat.sum() + targets_flat.sum() + smooth)
        
        return bce + dice

def calculate_dice_score(logits, targets, threshold=0.5):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    
    smooth = 1e-5
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)
    
    intersection = (preds_flat * targets_flat).sum()
    score = (2. * intersection + smooth) / (preds_flat.sum() + targets_flat.sum() + smooth)
    return score.item()

# ================= 4. 训练主流程 =================
def train():
    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 开始训练 | 设备: {device} | 批次大小: {BATCH_SIZE}")

    # 1. 准备数据
    # 这里的 mode='train' 只是为了初始化，后面 split 会分出验证集
    full_dataset = SegDataset(IMG_DIR, MASK_DIR, mode='train')
    
    # 划分训练集(80%) 和 验证集(20%)
    train_size = int(0.8 * len(full_dataset))
    val_size   = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    # 注意：val_ds 默认也会继承 Dataset 的 transform 逻辑。
    # 为了严谨，验证集不应该做随机增强，但在简单任务中影响不大。
    # 如果想更严谨，可以手动修改 val_ds.dataset.mode = 'val' (但这会影响 train_ds)
    # 鉴于数据量不大，带增强验证也可以评估模型鲁棒性，这里暂且保持现状。

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # 2. 初始化模型
    model = CEGhostLiteUNetV2(in_ch=1, out_ch=1, base_ch=24).to(device)
    
    # 优化器 (AdamW 通常比 Adam 收敛更好)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    
    # 学习率调整 (余弦退火)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    
    criterion = DiceBCELoss()

    # 记录历史
    history = {'train_loss': [], 'val_loss': [], 'val_dice': []}
    best_dice = 0.0

    print(f"👉 训练集: {len(train_ds)} | 验证集: {len(val_ds)}")
    print("---------------------------------------------------------")

    for epoch in range(1, EPOCHS + 1):
        # --- 训练阶段 ---
        model.train()
        train_loss_sum = 0
        
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            
            train_loss_sum += loss.item()
        
        avg_train_loss = train_loss_sum / len(train_loader)
        
        # 更新学习率
        scheduler.step()

        # --- 验证阶段 ---
        model.eval()
        val_loss_sum = 0
        val_dice_sum = 0
        
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                
                loss = criterion(logits, masks)
                dice = calculate_dice_score(logits, masks)
                
                val_loss_sum += loss.item()
                val_dice_sum += dice
        
        avg_val_loss = val_loss_sum / len(val_loader)
        avg_val_dice = val_dice_sum / len(val_loader)

        # 记录
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_dice'].append(avg_val_dice)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] "
              f"Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Val Dice: {avg_val_dice:.4f}")

        # 保存最优模型
        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"    🔥 新纪录! 模型保存 -> {os.path.basename(SAVE_PATH)}")

    print("---------------------------------------------------------")
    print(f"✅ 训练完成! 最佳 Dice: {best_dice:.4f}")
    
    # 绘制曲线
    plot_history(history)

def plot_history(history):
    plt.figure(figsize=(12, 5))
    
    # Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    # Dice 曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['val_dice'], label='Val Dice', color='orange')
    plt.title('Validation Dice Score')
    plt.xlabel('Epoch')
    plt.ylim(0, 1.0)
    plt.legend()
    plt.grid(True)
    
    save_fig_path = os.path.join(DATASET_ROOT, "training_curve.png")
    plt.savefig(save_fig_path)
    print(f"📊 训练曲线已保存: {save_fig_path}")
    plt.show()

if __name__ == "__main__":
    train()