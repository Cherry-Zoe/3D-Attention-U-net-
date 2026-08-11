from __future__ import print_function
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from model import AttentionUNet
from dataset import CT3D_Dataset
from losses import DiceLoss
from tqdm import tqdm
import os
import sys
from datetime import datetime

EPOCHS = 50
BATCH_SIZE = 1
LR = 1e-4
NUM_WORKERS = 0


def main():
    #训练日志
    log_filename = f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    sys.stdout = open(log_filename, 'w', encoding='utf-8')
    print(f"日志保存位置: {log_filename}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("当前设备:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, "FLARE22Train", "images")
    label_dir = os.path.join(base_dir, "FLARE22Train", "labels")

    #修改1：按病例列表手动划分（训练集 40 例，验证集 10 例）
    # 获取所有病例名称
    all_cases = [
        f.replace("_0000.nii.gz", "")
        for f in os.listdir(image_dir)
        if f.endswith(".nii.gz")
    ]

    train_cases = all_cases[:40]
    val_cases = all_cases[40:]

    print(f"总病例数: {len(all_cases)}")
    print(f"训练病例数: {len(train_cases)}")
    print(f"验证病例数: {len(val_cases)}")

    #修改2：分别创建训练集和验证集，并直接传入对应的 cases 列表
    train_dataset = CT3D_Dataset(image_dir, label_dir, mode='train', patches_per_case=5)
    train_dataset.cases = train_cases  # 覆盖为训练病例列表

    # 验证集：每个病例采样 1 个 Patch（中心裁剪）
    val_dataset = CT3D_Dataset(image_dir, label_dir, mode='val', patches_per_case=1)
    val_dataset.cases = val_cases  # 覆盖为验证病例列表

    # 打印确认信息
    print(f"训练集实际迭代数（每轮）: {len(train_dataset)}")  # 40 例 × 5 Patch = 200
    print(f"验证集实际迭代数（每轮）: {len(val_dataset)}")    # 10 例 × 1 Patch = 10


    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print(f"验证集 DataLoader 长度: {len(val_loader)}")  # 应为 10

    #加载模型
    model = AttentionUNet(n_channels=1, n_classes=2, base=8).to(device)
    # ========== 加载旧模型的部分权重（仅编码器） ==========
    old_weight_path = "best_attention_unet3D.pth"  # 你之前 0.703 的权重文件
    if os.path.exists(old_weight_path):
        print("发现旧权重文件，尝试加载编码器部分...")
        old_weights = torch.load(old_weight_path, map_location=device)
        new_weights = model.state_dict()
        
        # 筛选出属于编码器（inc, down）且尺寸完全匹配的层
        matched_layers = {}
        for name, param in old_weights.items():
            # 只取编码器部分（不含 up，不含 att_gate）
            if name.startswith(('inc', 'down')):
                if name in new_weights and new_weights[name].shape == param.shape:
                    matched_layers[name] = param
                    print(f"  加载层: {name}")
        
        # 更新权重
        new_weights.update(matched_layers)
        model.load_state_dict(new_weights,strict=False)
        print(f"成功加载 {len(matched_layers)} 个编码器层，解码器和注意力门将随机初始化")
    else:
        print("未找到旧权重，从头开始训练")
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = DiceLoss()

    scaler = torch.amp.GradScaler('cuda')

    best_dice = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for images, masks in progress_bar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        dice_score = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)

                val_loss += loss.item()

                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                intersection = (preds * masks).sum(dim=(1, 2, 3)).float()
                union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
                dice = (2 * intersection + 1e-5) / (union + 1e-5)
                dice_score += dice.mean().item()

        avg_val_loss = val_loss / len(val_loader)
        avg_dice = dice_score / len(val_loader)

        print(
            f"Epoch:{epoch}"
            f" Train Loss:{avg_train_loss:.4f}"
            f" Val Loss:{avg_val_loss:.4f}"
            f" Dice:{avg_dice:.4f}"
        )

        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(model.state_dict(), "best_attention_unet3D.pth")
            print(f"保存最佳模型 Dice={best_dice:.4f}")

    print("训练完成")


if __name__ == "__main__":
    main()