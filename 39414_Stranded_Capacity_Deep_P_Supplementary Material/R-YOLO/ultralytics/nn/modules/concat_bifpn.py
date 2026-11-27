# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
BiFPN style weighted concatenation - 简单替换 Concat 就能实现 BiFPN
"""

import torch
import torch.nn as nn

__all__ = ("Concat_BiFPN",)


class Concat_BiFPN(nn.Module):
    """
    BiFPN 风格的加权连接 - 直接替换 Concat 使用
    """
    
    def __init__(self, dimension=1):
        """
        Args:
            dimension: 连接的维度，默认为1（通道维度）
        """
        super().__init__()
        self.d = dimension
        # 可学习的权重参数，会根据输入数量自动调整
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.epsilon = 0.0001
 
    def forward(self, x):
        """
        Args:
            x: 输入特征图列表
        Returns:
            加权连接后的特征图
        """
        # 动态调整权重数量
        if len(x) != self.w.shape[0]:
            # 重新初始化权重参数以匹配输入数量
            self.w = nn.Parameter(torch.ones(len(x), dtype=torch.float32, device=x[0].device), requires_grad=True)
        
        w = self.w
        # 权重归一化
        weight = w / (torch.sum(w, dim=0) + self.epsilon)
        
        # 加权特征融合
        weighted_features = []
        for i, feature in enumerate(x):
            weighted_features.append(weight[i] * feature)
        
        return torch.cat(weighted_features, self.d)