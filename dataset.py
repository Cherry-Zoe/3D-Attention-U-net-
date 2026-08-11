import torch
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
import os

class CT3D_Dataset(Dataset):
    def __init__(self, image_dir, label_dir, patch_size=(96,96,96),mode='train',patches_per_case=1):
        """
        mode: 'train' 或 'val'
        - train: 使用导向裁剪（以胰腺为中心），保证每个 patch 至少包含部分胰腺
        - val:   使用中心裁剪（取体积中央区域），保证评估稳定
        """

        self.image_dir = image_dir
        self.label_dir = label_dir
        self.patch_size=patch_size
        self.mode=mode
        self.patches_per_case=patches_per_case
        
        self.cases = []

        files=[f for f in os.listdir(image_dir)if f.endswith(".nii.gz")]
        for f in files:
            case=f.replace("_0000.nii.gz","")
            self.cases.append(case)
        print(f'病例数量：{len(self.cases)}，模式：{mode}')

    def __len__(self):
        return len(self.cases)*self.patches_per_case

    #裁剪体积中央区域的patch
    def crop_patchcenter(self,img,label):
        D,H,W=img.shape
        pd,ph,pw=self.patch_size

        # 如果尺寸不足，padding
        if D<pd or H<ph or W<pw:
            pad_d=max(pd-D,0)
            pad_h=max(ph-H,0)
            pad_w=max(pw-W,0)

            img=np.pad(img,((0,pad_d),(0,pad_h),(0,pad_w)))
            label = np.pad(label, ((0, pad_d), (0, pad_h), (0, pad_w)))
            D,H,W=img.shape

        # 取中央区域
        d = (D - pd) // 2
        h = (H - ph) // 2
        w = (W - pw) // 2
        return img[d:d+pd, h:h+ph, w:w+pw], label[d:d+pd, h:h+ph, w:w+pw]

    def crop_patch_guided(self, img, label, pancreas_label=6, max_attempts=10):
        """
        导向裁剪：随机选择一个胰腺像素作为锚点，裁剪包含该锚点的 patch。
        如果未找到胰腺，则回退到中心裁剪。
        """
        D, H, W = img.shape
        pd, ph, pw = self.patch_size

        # 如果尺寸不足则 padding
        if D < pd or H < ph or W < pw:
            pad_d = max(pd - D, 0)
            pad_h = max(ph - H, 0)
            pad_w = max(pw - W, 0)
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)))
            label = np.pad(label, ((0, pad_d), (0, pad_h), (0, pad_w)))
            D, H, W = img.shape

        # 查找所有胰腺像素
        pancreas_pos = np.argwhere(label == pancreas_label)
        if len(pancreas_pos) == 0:
            # 无胰腺，回退到中心裁剪
            return self.crop_patchcenter(img, label)

        # 尝试多次，确保裁剪到的 patch 包含胰腺
        for _ in range(max_attempts):
            # 随机选一个胰腺像素
            idx = np.random.randint(len(pancreas_pos))
            center_d, center_h, center_w = pancreas_pos[idx]

            # 计算裁剪起始点，使 anchor 位于 patch 内部
            d = np.random.randint(max(0, center_d - pd + 1), min(center_d + 1, D - pd + 1))
            h = np.random.randint(max(0, center_h - ph + 1), min(center_h + 1, H - ph + 1))
            w = np.random.randint(max(0, center_w - pw + 1), min(center_w + 1, W - pw + 1))

            # 检查裁剪后的 patch 是否包含胰腺（至少一个像素）
            patch_label = label[d:d+pd, h:h+ph, w:w+pw]
            if np.max(patch_label) == pancreas_label:
                return img[d:d+pd, h:h+ph, w:w+pw], patch_label

        # 若重试失败，回退到中心裁剪
        return self.crop_patchcenter(img, label)

    def __getitem__(self, index):
        case_idx=index // self.patches_per_case
        case=self.cases[case_idx]

        # 图像路径
        img_path = os.path.join(self.image_dir, case + '_0000.nii.gz')

        # 标签路径
        label_path = os.path.join(self.label_dir,case +'.nii.gz')

        # 加载图像和标签
        img = nib.load(img_path).get_fdata()
        lbl = nib.load(label_path).get_fdata()

        # 归一化
        img=(img-img.mean())/(img.std()+1e-8)
        #二值化
        label=(lbl==6).astype(np.float32)

       # 根据模式选择裁剪方式
        if self.mode == 'train':
            img_patch, label_patch = self.crop_patch_guided(img, label)
        else:  # val 模式
            img_patch, label_patch = self.crop_patchcenter(img, label)

        img_tensor = torch.from_numpy(img_patch).float().unsqueeze(0)  # (1, D, H, W)
        label_tensor = torch.from_numpy(label_patch).long()            # (D, H, W)

        return img_tensor, label_tensor