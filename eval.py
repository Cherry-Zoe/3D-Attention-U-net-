import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from model import AttentionUNet
from dataset import CT3D_Dataset   # ★ 改为 3D 数据集
from losses import DiceLoss
from tqdm import tqdm


def evaluate(model, dataloader, device):
    """评估 3D 模型，计算 Dice"""
    model.eval()
    dice_scores = []
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="评估中"):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            # 3D Dice：维度为 (B, D, H, W)
            intersection = (preds * masks).sum(dim=(1, 2, 3)).float()
            union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
            dice = (2.0 * intersection + 1e-5) / (union + 1e-5)
            dice_scores.extend(dice.cpu().numpy())

    return np.mean(dice_scores), np.std(dice_scores)


def visualize_predictions(model, dataloader, device, num_samples=5):
    """
    可视化 3D 预测结果
    每个样本展示三个视图：轴向、冠状、矢状（取中间切片）
    """
    model.eval()
    vis_data = []

    with torch.no_grad():
        for i, (img, mask) in enumerate(dataloader):
            if i >= num_samples:
                break

            img = img.to(device)
            logits = model(img)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).cpu().numpy()[0]   # (D, H, W)

            img_np = img.cpu().numpy()[0, 0]   # (D, H, W)
            mask_np = mask.cpu().numpy()[0]    # (D, H, W)

            # ★ 打印形状以便调试（可选）
            # print(f"样本 {i+1} 形状: img={img_np.shape}, mask={mask_np.shape}, pred={pred.shape}")

            # 取中间切片
            d_mid = img_np.shape[0] // 2
            h_mid = img_np.shape[1] // 2
            w_mid = img_np.shape[2] // 2

            vis_data.append({
                'axial': (img_np[d_mid, :, :], mask_np[d_mid, :, :], pred[d_mid, :, :]),
                'coronal': (img_np[:, h_mid, :], mask_np[:, h_mid, :], pred[:, h_mid, :]),
                'sagittal': (img_np[:, :, w_mid], mask_np[:, :, w_mid], pred[:, :, w_mid])
            })

    return vis_data


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, 'FLARE22Train', 'images')
    label_dir = os.path.join(base_dir, 'FLARE22Train', 'labels')

    # ★ 修改：使用 3D 数据集，验证模式用中心裁剪
    full_dataset = CT3D_Dataset(image_dir, label_dir, mode='val', patches_per_case=1)

    # 取后 10 个病例作为验证集（与 train3D.py 保持一致）
    # 但为了确保取到的是正确的病例，我们先获取 cases 列表，然后手动切片
    all_cases = full_dataset.cases
    val_cases = all_cases[40:]   # 后 10 个
    full_dataset.cases = val_cases

    print(f"验证病例数: {len(full_dataset.cases)}")
    print(f"验证集实际迭代数: {len(full_dataset)}")

    val_loader = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=0)

    # ★ 加载 3D 模型（注意 base 要与训练时一致）
    model = AttentionUNet(n_channels=1, n_classes=2, base=8).to(device)
    model.load_state_dict(torch.load('best_attention_unet3D.pth', map_location=device))
    print("✅ 3D 模型加载成功")

    # 评估
    mean_dice, std_dice = evaluate(model, val_loader, device)
    print(f"验证集 Dice 平均值: {mean_dice:.4f} ± {std_dice:.4f}")

    # 可视化
    vis_data = visualize_predictions(model, val_loader, device, num_samples=5)

    # 绘图：5 行 × 3 列（轴向、冠状、矢状），每列 3 张图（CT、GT、Pred）
    fig, axes = plt.subplots(5, 9, figsize=(20, 15))
    for i in range(5):
        for j, view_name in enumerate(['轴向', '冠状', '矢状']):
            view_key = ['axial', 'coronal', 'sagittal'][j]
            img, gt, pred = vis_data[i][view_key]

            # 第 1 列：CT 切片
            axes[i, j*3 + 0].imshow(img, cmap='gray')
            axes[i, j*3 + 0].set_title(f'{view_name} CT')
            axes[i, j*3 + 0].axis('off')

            # 第 2 列：真实标签
            axes[i, j*3 + 1].imshow(gt, cmap='gray')
            axes[i, j*3 + 1].set_title(f'{view_name} GT')
            axes[i, j*3 + 1].axis('off')

            # 第 3 列：预测
            axes[i, j*3 + 2].imshow(pred, cmap='gray')
            axes[i, j*3 + 2].set_title(f'{view_name} Pred')
            axes[i, j*3 + 2].axis('off')

    plt.tight_layout()
    plt.savefig('可视化结果3D.png', dpi=200)
    print("✅ 3D 可视化结果已保存为 可视化结果3D.png")


if __name__ == '__main__':
    main()