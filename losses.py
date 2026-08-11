import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,logits,targets):
        # logits: (B, C, D, H, W)
        # targets: (B, D, H, W)
        probs=F.softmax(logits,dim=1)
        targets=F.one_hot(targets,2)
        targets=targets.permute(0,4,1,2,3).float()

        #计算每个类别的dice
        intersection=(probs*targets).sum(dim=(2,3,4))
        union=(probs+targets).sum(dim=(2,3,4))
        dice=(2.0*intersection+1e-5)/(union +1e-5)

        #返回平均dice损失
        return 1-dice.mean()
