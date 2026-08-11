import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import CT3D_Dataset
from tqdm import tqdm

#模型加载
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class Down(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.down = nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv(in_c, out_c)
        )
    def forward(self, x):
        return self.down(x)

class AttentionGateVis(nn.Module):
    def __init__(self, x_c, g_c):
        super().__init__()
        int_ch = max(x_c, 16)  # 与 train3D.py 中的设置一致
        self.wx = nn.Conv3d(x_c, int_ch, 1)
        self.wg = nn.Conv3d(g_c, int_ch, 1)
        self.psi = nn.Conv3d(int_ch, 1, 1)
        self.bn = nn.BatchNorm3d(int_ch)

    def forward(self, x, g):
        if x.shape[2:] != g.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="trilinear", align_corners=False)
        combined = self.bn(torch.relu(self.wx(x) + self.wg(g)))
        alpha = torch.sigmoid(self.psi(combined))
        return x * alpha, alpha

class UpVis(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_c, out_c, kernel_size=2, stride=2)
        self.att_gate = AttentionGateVis(out_c, out_c)
        self.conv = DoubleConv(2 * out_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        skip_att, alpha = self.att_gate(skip, x)
        x = torch.cat([skip_att, x], dim=1)
        return self.conv(x), alpha

class AttentionUNetVis(nn.Module):
    def __init__(self, n_channels=1, n_classes=2, base=8):
        super().__init__()
        self.inc = DoubleConv(n_channels, base)
        self.down1 = Down(base, base*2)
        self.down2 = Down(base*2, base*4)
        self.down3 = Down(base*4, base*8)

        self.up1 = UpVis(base*8, base*4)
        self.up2 = UpVis(base*4, base*2)
        self.up3 = UpVis(base*2, base)

        self.outc = nn.Conv3d(base, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        alphas = []
        x, alpha1 = self.up1(x4, x3)
        alphas.append(alpha1)
        x, alpha2 = self.up2(x, x2)
        alphas.append(alpha2)
        x, alpha3 = self.up3(x, x1)
        alphas.append(alpha3)

        logits = self.outc(x)
        return logits, alphas


#可视化的主函数

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(base_dir, 'FLARE22Train', 'images')
    label_dir = os.path.join(base_dir, 'FLARE22Train', 'labels')

    # 使用验证模式（中心裁剪），取前 3 个病例
    full_dataset = CT3D_Dataset(image_dir, label_dir, mode='val')
    val_loader = DataLoader(full_dataset, batch_size=1, shuffle=False, num_workers=0)

    # 加载模型（使用上面定义的新类）
    model = AttentionUNetVis(n_channels=1, n_classes=2, base=8).to(device)
    # ★ 使用 strict=False 忽略 BN 的 num_batches_tracked 不匹配（不影响推理）
    model.load_state_dict(torch.load('best_attention_unet3D.pth', map_location=device), strict=False)
    model.eval()
    print("模型加载成功")

    # 只取前 3 个样本进行可视化
    num_samples = min(3, len(val_loader))
    samples = []
    for i, (img, mask) in enumerate(val_loader):
        if i >= num_samples:
            break
        img = img.to(device)
        with torch.no_grad():
            logits, alphas = model(img)   # alphas = [alpha1, alpha2, alpha3]
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).cpu().numpy()[0]

        # 取最细尺度的注意力系数（alpha3，索引为2）
        alpha_fine = alphas[2]  # (B, 1, D, H, W)
        # 上采样到原始 Patch 尺寸（96, 96, 96）
        alpha_upsampled = torch.nn.functional.interpolate(
            alpha_fine,
            size=img.shape[2:],  # (D, H, W)
            mode='trilinear',
            align_corners=False
        ).cpu().numpy()[0, 0]  # (D, H, W)

        samples.append({
            'img': img.cpu().numpy()[0, 0],    # (D, H, W)
            'mask': mask.cpu().numpy()[0],     # (D, H, W)
            'pred': pred,                      # (D, H, W)
            'alpha': alpha_upsampled           # (D, H, W)
        })

    #绘图
    fig, axes = plt.subplots(num_samples, 12, figsize=(24, 6 * num_samples))

    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i, sample in enumerate(samples):
        img = sample['img']
        mask = sample['mask']
        pred = sample['pred']
        alpha = sample['alpha']

        # 取中间切片
        d_mid = img.shape[0] // 2
        h_mid = img.shape[1] // 2
        w_mid = img.shape[2] // 2

        views = [
            ('轴向', img[d_mid, :, :], mask[d_mid, :, :], pred[d_mid, :, :], alpha[d_mid, :, :]),
            ('冠状', img[:, h_mid, :], mask[:, h_mid, :], pred[:, h_mid, :], alpha[:, h_mid, :]),
            ('矢状', img[:, :, w_mid], mask[:, :, w_mid], pred[:, :, w_mid], alpha[:, :, w_mid]),
        ]

        for j, (view_name, img_slice, mask_slice, pred_slice, alpha_slice) in enumerate(views):
            col_offset = j * 4

            # 1. CT 切片（灰度）
            axes[i, col_offset + 0].imshow(img_slice, cmap='gray')
            axes[i, col_offset + 0].set_title(f'{view_name} CT', fontsize=10)
            axes[i, col_offset + 0].axis('off')

            # 2. 真实标签（灰度）
            axes[i, col_offset + 1].imshow(mask_slice, cmap='gray')
            axes[i, col_offset + 1].set_title(f'{view_name} GT', fontsize=10)
            axes[i, col_offset + 1].axis('off')

            # 3. 预测（灰度）
            axes[i, col_offset + 2].imshow(pred_slice, cmap='gray')
            axes[i, col_offset + 2].set_title(f'{view_name} Pred', fontsize=10)
            axes[i, col_offset + 2].axis('off')

            # 4.  注意力热力图（叠加在 CT 上）
            axes[i, col_offset + 3].imshow(img_slice, cmap='gray')
            im = axes[i, col_offset + 3].imshow(alpha_slice, cmap='hot', alpha=0.6, vmin=0, vmax=1)
            axes[i, col_offset + 3].set_title(f'{view_name} Attention', fontsize=10)
            axes[i, col_offset + 3].axis('off')
            # 添加颜色条（只加在第一个视图上）
            if i == 0 and j == 0:
                plt.colorbar(im, ax=axes[i, col_offset + 3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig('注意力热力图3D.png', dpi=200, bbox_inches='tight')
    print("注意力热力图已保存为 注意力热力图3D.png")


if __name__ == '__main__':
    main()