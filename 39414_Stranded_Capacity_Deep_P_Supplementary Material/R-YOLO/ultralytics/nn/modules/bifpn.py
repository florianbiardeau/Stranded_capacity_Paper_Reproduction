# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
BiFPN (Bidirectional Feature Pyramid Network) implementation for YOLO models.

This module implements BiFPN as described in EfficientDet paper:
"EfficientDet: Scalable and Efficient Object Detection" by Tan et al.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

__all__ = ("BiFPN", "GetIndex")


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution used in BiFPN."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class BiFPNLayer(nn.Module):
    """Single BiFPN layer with weighted feature fusion."""
    
    def __init__(self, channels: int, epsilon: float = 1e-4):
        super().__init__()
        self.epsilon = epsilon
        self.channels = channels
        
        # Top-down pathway weights
        self.w1 = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.w2 = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        
        # Bottom-up pathway weights  
        self.w1_up = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.w2_up = nn.Parameter(torch.ones(3, dtype=torch.float32), requires_grad=True)
        
        # Convolution layers
        self.conv_p4_td = DepthwiseSeparableConv(channels, channels)
        self.conv_p3_td = DepthwiseSeparableConv(channels, channels)
        self.conv_p4_out = DepthwiseSeparableConv(channels, channels)
        self.conv_p5_out = DepthwiseSeparableConv(channels, channels)
        
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Forward pass of BiFPN layer.
        
        Args:
            features: List of feature maps [P3, P4, P5]
            
        Returns:
            List of refined feature maps [P3_out, P4_out, P5_out]
        """
        p3, p4, p5 = features
        
        # Top-down pathway
        # P4_td = (w1[0] * P4 + w1[1] * Resize(P5)) / (w1[0] + w1[1] + epsilon)
        w1_norm = F.relu(self.w1)
        w1_sum = w1_norm.sum() + self.epsilon
        p5_upsampled = F.interpolate(p5, size=p4.shape[2:], mode='nearest')
        p4_td = self.conv_p4_td((w1_norm[0] * p4 + w1_norm[1] * p5_upsampled) / w1_sum)
        
        # P3_td = (w2[0] * P3 + w2[1] * Resize(P4_td)) / (w2[0] + w2[1] + epsilon)
        w2_norm = F.relu(self.w2[:2])
        w2_sum = w2_norm.sum() + self.epsilon
        p4_td_upsampled = F.interpolate(p4_td, size=p3.shape[2:], mode='nearest')
        p3_out = self.conv_p3_td((w2_norm[0] * p3 + w2_norm[1] * p4_td_upsampled) / w2_sum)
        
        # Bottom-up pathway
        # P4_out = (w1_up[0] * P4 + w1_up[1] * P4_td + w1_up[2] * Resize(P3_out)) / (sum + epsilon)
        w1_up_norm = F.relu(self.w1_up)
        w1_up_sum = w1_up_norm.sum() + self.epsilon
        p3_out_downsampled = F.max_pool2d(p3_out, kernel_size=2, stride=2)
        p4_out = self.conv_p4_out((w1_up_norm[0] * p4 + w1_up_norm[1] * p4_td + 
                                  w1_up_norm[1] * p3_out_downsampled) / w1_up_sum)
        
        # P5_out = (w2_up[0] * P5 + w2_up[1] * Resize(P4_out)) / (sum + epsilon)
        w2_up_norm = F.relu(self.w2_up[:2])
        w2_up_sum = w2_up_norm.sum() + self.epsilon
        p4_out_downsampled = F.max_pool2d(p4_out, kernel_size=2, stride=2)
        p5_out = self.conv_p5_out((w2_up_norm[0] * p5 + w2_up_norm[1] * p4_out_downsampled) / w2_up_sum)
        
        return [p3_out, p4_out, p5_out]


class BiFPN(nn.Module):
    """
    Bidirectional Feature Pyramid Network (BiFPN).
    
    Args:
        channels (int): Number of channels for all feature maps
        num_layers (int): Number of BiFPN layers to stack
        epsilon (float): Small value to avoid division by zero
    """
    
    def __init__(self, channels: int, num_layers: int = 1, epsilon: float = 1e-4):
        super().__init__()
        self.num_layers = num_layers
        self.channels = channels
        
        # Stack multiple BiFPN layers
        self.layers = nn.ModuleList([
            BiFPNLayer(channels, epsilon) for _ in range(num_layers)
        ])
        
    def forward(self, features) -> List[torch.Tensor]:
        """
        Forward pass through BiFPN.
        
        Args:
            features: List of feature maps [P3, P4, P5] with same channels
                     OR single tensor if called from YOLO parsing
            
        Returns:
            List of refined feature maps [P3, P4, P5]
        """
        # Handle case where features is a single tensor (shouldn't happen in normal use)
        if isinstance(features, torch.Tensor):
            raise ValueError("BiFPN expects a list of feature tensors, got single tensor")
        
        # Ensure we have exactly 3 features
        if len(features) != 3:
            raise ValueError(f"BiFPN expects exactly 3 feature maps, got {len(features)}")
        
        x = features
        for layer in self.layers:
            x = layer(x)
        return x


class GetIndex(nn.Module):
    """
    Extract specific index from a list/tuple of tensors.
    
    This is used to split BiFPN output back into individual feature maps.
    """
    
    def __init__(self, index: int):
        super().__init__()
        self.index = index
        
    def forward(self, x):
        """Extract tensor at specified index."""
        if isinstance(x, (list, tuple)):
            return x[self.index]
        else:
            raise ValueError(f"Expected list or tuple, got {type(x)}")