import torch
import torch.nn as nn
import torch.nn.functional as F

#基础卷积块
class DoubleConv(nn.Module):
    #两次卷积+BN+RELU
    def __init__(self,in_c,out_c):
        super().__init__()
        self.conv=nn.Sequential(
            nn.Conv3d(in_c,out_c,3,padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c,out_c,3,padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self,x):
        return self.conv(x)

#下采样块
class Down(nn.Module):
    #最大池化+DoubleConv
    def __init__(self,in_c,out_c):
        super().__init__()
        self.down=nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv(in_c,out_c)
        )
    def forward(self, x):
        return self.down(x)

#注意力门
class AttentionGate(nn.Module):
    def __init__(self,x_c,g_c):
        """
        x_c: 跳跃连接的特征通道数
        g_c:  门控信号的特征通道数（来自解码器上采样）
        """
        super().__init__()

        int_ch = max(x_c, 16)  # 至少 16 个通道
        
        self.wx = nn.Conv3d(x_c, int_ch, 1)
        self.wg = nn.Conv3d(g_c, int_ch, 1)
        self.psi = nn.Conv3d(int_ch, 1, 1)
        self.bn = nn.BatchNorm3d(int_ch)  # 加 BN 稳定训练

    def forward(self,x,g):
        if x.shape[2:] != g.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="trilinear", align_corners=False)
        combined = self.bn(torch.relu(self.wx(x) + self.wg(g)))
        alpha = torch.sigmoid(self.psi(combined))
        return x * alpha, alpha


#上采样块（带注意力门）
class Up(nn.Module):
    #上采样+注意力门+跳跃连接+双卷积
    def __init__(self,in_c,out_c):
        """
        in_c:  下层特征通道数（准备上采样）
        out_c: 该层输出通道数（也是跳跃连接的通道数）
        """
        super().__init__()
        self.up=nn.ConvTranspose3d(in_c,out_c,kernel_size=2,stride=2)
        #注意力门：跳跃连接=out  门控信号=out
        self.att_gate=AttentionGate(out_c,out_c)
        self.conv=DoubleConv(2*out_c,out_c)
    def forward(self,x,skip):
        """
        x:下层特征
        skip：跳跃连接
        """
        #上采样
        x=self.up(x)
        if x.shape[2:]!=skip.shape[2:]:
            x=F.interpolate(x,size=skip.shape[2:], mode="trilinear",align_corners=False)
        skip = self.att_gate(skip, x)[0]  # 只取第一个返回值
        x=torch.cat([skip,x],dim=1)

        return self.conv(x)

#Attention U-Net
class AttentionUNet(nn.Module):
    """
    论文中：4层下采样，64个基础通道
    """
    def __init__(self,n_channels=1,n_classes=2,base=16):
        super().__init__()
        #编码器
        self.inc=DoubleConv(n_channels,base)
        self.down1=Down(base,base*2)
        self.down2=Down(base*2,base*4)
        self.down3=Down(base*4,base*8)

        #带注意力门的解码器
        self.up1=Up(base *8,base*4)
        self.up2=Up(base*4,base*2)
        self.up3=Up(base*2,base)

        #输出层
        self.outc=nn.Conv3d(base,n_classes,kernel_size=1)

    def forward(self,x):
        x1=self.inc(x)
        x2=self.down1(x1)
        x3=self.down2(x2)
        x4=self.down3(x3)

        x=self.up1(x4,x3)
        x=self.up2(x,x2)
        x=self.up3(x,x1)
        return self.outc(x)

# ========== 以下为可视化专用类==========

class AttentionGateVis(nn.Module):
    """与 AttentionGate 结构相同，forward 额外返回 alpha"""
    def __init__(self, x_c, g_c):
        super().__init__()
        self.wx = nn.Conv3d(x_c, x_c // 2, 1)
        self.wg = nn.Conv3d(g_c, x_c // 2, 1)
        self.psi = nn.Conv3d(x_c // 2, 1, 1)

    def forward(self, x, g):
        if x.shape[2:] != g.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="trilinear", align_corners=False)
        combined = torch.relu(self.wx(x) + self.wg(g))
        alpha = torch.sigmoid(self.psi(combined))   #热力图的原始数据
        return x * alpha, alpha                     # 返回加权特征 + 注意力系数


class UpVis(nn.Module):
    """与 Up 结构相同，forward 额外返回 alpha"""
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
    """
    用于可视化的 Attention U-Net（3D）
    与训练版结构完全一致，但 forward 会返回（logits, alphas_list）
    """
    def __init__(self, n_channels=1, n_classes=2, base=8):
        super().__init__()
        # 编码器
        self.inc = DoubleConv(n_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)

        # 解码器（使用 Vis 版本）
        self.up1 = UpVis(base * 8, base * 4)
        self.up2 = UpVis(base * 4, base * 2)
        self.up3 = UpVis(base * 2, base)

        self.outc = nn.Conv3d(base, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # 收集每一层的注意力系数（从粗到细）
        alphas = []
        x, alpha1 = self.up1(x4, x3)
        alphas.append(alpha1)  # 最粗尺度
        x, alpha2 = self.up2(x, x2)
        alphas.append(alpha2)
        x, alpha3 = self.up3(x, x1)
        alphas.append(alpha3)  # 最细尺度（最高分辨率）

        logits = self.outc(x)
        return logits, alphas