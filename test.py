import os
import nibabel as nib
import numpy as np

image_dir = 'FLARE22Train/images'
label_dir = 'FLARE22Train/labels'

# 1. 检查图像文件名
img_files = [f for f in os.listdir(image_dir) if f.endswith('.nii.gz')]
print("图像文件示例:", img_files[:3])

# 2. 检查标签文件名
lbl_files = [f for f in os.listdir(label_dir) if f.endswith('.nii.gz')]
print("标签文件示例:", lbl_files[:3])

# 3. 尝试匹配第一个病例
case_name = img_files[0].replace('_0000.nii.gz', '')  # 去除 _0000 后缀
img_path = os.path.join(image_dir, img_files[0])
lbl_path = os.path.join(label_dir, case_name + '.nii.gz')
alt_path = os.path.join(label_dir, case_name + '_seg.nii.gz')

print(f"\n图像路径: {img_path} 存在? {os.path.exists(img_path)}")
print(f"标签路径: {lbl_path} 存在? {os.path.exists(lbl_path)}")
print(f"备选标签: {alt_path} 存在? {os.path.exists(alt_path)}")

# 4. 如果找到了标签文件，读取并查看唯一值
if os.path.exists(lbl_path):
    lbl = nib.load(lbl_path).get_fdata()
    print(f"\n标签文件 {case_name}.nii.gz 的 unique 值: {np.unique(lbl)}")
elif os.path.exists(alt_path):
    lbl = nib.load(alt_path).get_fdata()
    print(f"\n标签文件 {case_name}_seg.nii.gz 的 unique 值: {np.unique(lbl)}")
else:
    print("未找到任何匹配的标签文件！")