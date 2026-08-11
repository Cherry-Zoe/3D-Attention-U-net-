from __future__ import print_function
import torch
import torch.optim as optim
from torch.utils.data import DataLoader,random_split
from model import AttentionUNet
from dataset import CT3D_Dataset
from losses import DiceLoss
from tqdm import tqdm
import os
import sys
from datetime import datetime

#配置
EPOCHS = 60
BATCH_SIZE = 1 
LR = 1e-4
NUM_WORKERS = 0 

def main():
    #日志文件记录！
    log_filename = f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    sys.stdout = open(log_filename, 'w', encoding='utf-8')
    print(f"日志将保存至: {log_filename}")
    #1.设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    #2.加载数据
    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, 'FLARE22Train', 'images')
    label_dir = os.path.join(base_dir, 'FLARE22Train', 'labels')

    full_dataset = CT3D_Dataset(image_dir, label_dir)
    print(f"总切片数量: {len(full_dataset)}")

    # 划分训练集与验证集 (80%、20%)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    print(f"训练切片数: {len(train_dataset)}, 验证切片数: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    #3.初始化模型
    model = AttentionUNet(n_channels=1, n_classes=2).to(device)
    # 加载已有权重（新修改）
    checkpoint_path = 'best_attention_unet.pth'
    start_epoch = 1
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"加载已有权重: {checkpoint_path}")
        start_epoch = 11  # 从第11轮开始
    else:
        print("未找到已有权重，从头开始训练")
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = DiceLoss()
    best_dice = 0.5264 

    #4.训练循环
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}训练')
        for images, masks in progress_bar:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

        avg_train_loss = train_loss / len(train_loader)

        #验证
        model.eval()
        val_loss = 0.0
        dice_score = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)
                val_loss += loss.item()

                # 计算 Dice（前景类，假设类别1为目标）
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                
                intersection = (preds * masks).sum(dim=(1, 2)).float()
                union = preds.sum(dim=(1, 2)) + masks.sum(dim=(1, 2))
                dice = (2. * intersection + 1e-5) / (union + 1e-5)
                dice_score += dice.mean().item()

        avg_val_loss = val_loss / len(val_loader)
        avg_dice = dice_score / len(val_loader)

        print(f'Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Dice={avg_dice:.4f}')

        #保存最佳模型
        if avg_dice > best_dice:
            best_dice = avg_dice
            torch.save(model.state_dict(), 'best_attention_unet.pth')
            print(f'最佳模型已保存，Dice = {best_dice:.4f} ***')

    print("训练完成")

if __name__ == '__main__':
    main()