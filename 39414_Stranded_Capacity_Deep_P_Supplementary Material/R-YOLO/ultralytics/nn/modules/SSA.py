import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.models.layers import trunc_normal_, DropPath, to_2tuple


layer_scale = True
init_value = 1e-6

__all__=['SSA']

# class Mlp(nn.Module):
#     def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Linear(in_features, hidden_features)
#         self.dwconv = DWConv(hidden_features)
#         self.act = act_layer()
#         self.fc2 = nn.Linear(hidden_features, out_features)
#         self.drop = nn.Dropout(drop)
#         self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             trunc_normal_(m.weight, std=.02)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
#         elif isinstance(m, nn.Conv2d):
#             fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
#             fan_out //= m.groups
#             m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
#             if m.bias is not None:
#                 m.bias.data.zero_()

#     def forward(self, x, H, W):
#         x = self.fc1(x)
#         x = self.dwconv(x, H, W)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x


# class CMlp(nn.Module):
#     def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
#         self.act = act_layer()
#         self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
#         self.drop = nn.Dropout(drop)

#     def forward(self, x):
#         # print(x.shape)
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x


# class DWConv(nn.Module):
#     def __init__(self, dim=768):
#         super(DWConv, self).__init__()
#         self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

#     def forward(self, x, H, W):
#         B, N, C = x.shape
#         x = x.transpose(1, 2).view(B, C, H, W)
#         x = self.dwconv(x)
#         x = x.flatten(2).transpose(1, 2)

#         return x


# class Attention(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = qk_scale or head_dim ** -0.5

#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#     def forward(self, x):
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]
#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)

#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x

# def block(x, block_size):
#     B, H, W, C = x.shape
#     pad_h = (block_size - H % block_size) % block_size
#     pad_w = (block_size - W % block_size) % block_size
#     if pad_h > 0 or pad_w > 0:
#         x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
#     Hp, Wp = H + pad_h, W + pad_w
#     x = x.reshape(B, Hp // block_size, block_size, Wp // block_size, block_size, C)
#     x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
#     return x, H, Hp, C

# def unblock(x, Ho):
#     B, H, W, win_H, win_W, C = x.shape
#     x = x.permute(0, 1, 3, 2, 4, 5).contiguous().reshape(B, H * win_H, W * win_W, C)
#     Wp = Hp = H * win_H
#     Wo = Ho
#     if Hp > Ho or Wp > Wo:
#         x = x[:, :Ho, :Wo, :].contiguous()
#     return x

# def alter_sparse(x, sparse_size=4):
#     x = x.permute(0, 2, 3, 1)
#     assert x.shape[1] % sparse_size == 0 & x.shape[2] % sparse_size == 0, 'image size should be divisible by block_size'
#     grid_size = x.shape[1] // sparse_size
#     out, H, Hp, C = block(x, grid_size)
#     out = out.permute(0, 3, 4, 1, 2, 5).contiguous()
#     out = out.reshape(-1, sparse_size, sparse_size, C)
#     out = out.permute(0, 3, 1, 2)
#     return out, H, Hp, C

# def alter_unsparse(x, H, Hp, C, sparse_size=8):
#     x = x.permute(0, 2, 3, 1)
#     x = x.reshape(-1, Hp // sparse_size, Hp // sparse_size, sparse_size, sparse_size, C)
#     x = x.permute(0, 3, 4, 1, 2, 5).contiguous()
#     out = unblock(x, H)
#     out = out.permute(0, 3, 1, 2)
#     return out




# class SpatialECA(nn.Module):
#     def __init__(self, channels, k_size=3):
#         super().__init__()
#         self.spatial_attn = nn.Sequential(
#             nn.Conv2d(channels, 1, kernel_size=1, bias=False),
#             nn.Sigmoid()
#         )
#         self.conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):  # x: [B, C, H, W]
#         spatial_weight = self.spatial_attn(x)            # [B, 1, H, W]
#         x_weighted = x * spatial_weight                  # [B, C, H, W]
#         y = F.adaptive_avg_pool2d(x_weighted, 1)         # [B, C, 1, 1]
#         y = self.conv1d(y.squeeze(-1).transpose(1, 2))   # [B, 1, C]
#         y = self.sigmoid(y).transpose(1, 2).unsqueeze(-1)  # [B, C, 1, 1]
#         return x * y                                     # 通道加权


# class SSA(nn.Module):
#     def __init__(self, dim, num_heads=4, sparse_size=2, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0.,
#                  attn_drop=0.,drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
#         super().__init__()
#         self.pos_embed = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
#         self.norm1 = norm_layer(dim)
#         self.attn = Attention(
#             dim,
#             num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
#             attn_drop=attn_drop, proj_drop=drop)
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
#         self.seca = SpatialECA(dim)
#         global layer_scale
#         self.ls = layer_scale
#         self.sparse_size = sparse_size
#         if self.ls:
#             global init_value
#             # print(f"Use layer_scale: {layer_scale}, init_values: {init_value}")
#             self.gamma_1 = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True)
#             self.gamma_2 = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True)
#     def forward(self, x):
#         x = self.seca(x)
#         x_befor = x.flatten(2).transpose(1, 2)
#         B, N, H, W = x.shape
#         if self.ls:
#             x, Ho, Hp, C = alter_sparse(x, self.sparse_size)
#             Bf, Nf, Hf, Wf = x.shape
#             x = x.flatten(2).transpose(1, 2)
#             x = self.attn(self.norm1(x))
#             x = x.transpose(1, 2).reshape(Bf, Nf, Hf, Wf)
#             x = alter_unsparse(x, Ho, Hp, C, self.sparse_size)
#             x = x.flatten(2).transpose(1, 2)
#             x = x_befor + self.drop_path(self.gamma_1 * x)
#             x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x), H, W))
#         else:
#             x, Ho, Hp, C = alter_sparse(x, self.sparse_size)
#             Bf, Nf, Hf, Wf = x.shape
#             x = x.flatten(2).transpose(1, 2)
#             x = self.attn(self.norm1(x))
#             x = x.transpose(1, 2).reshape(Bf, Nf, Hf, Wf)
#             x = alter_unsparse(x, Ho, Hp, C, self.sparse_size)
#             x = x.flatten(2).transpose(1, 2)
#             x = x_befor + self.drop_path(x)
#             x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
#         x = x.transpose(1, 2).reshape(B, N, H, W)
#         return x
# def autopad(k, p=None, d=1):  # kernel, padding, dilation
#     """Pad to 'same' shape outputs."""
#     if d > 1:
#         k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
#     if p is None:
#         p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
#     return p


# class Conv(nn.Module):
#     """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
#     default_act = nn.SiLU()  # default activation

#     def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
#         """Initialize Conv layer with given arguments including activation."""
#         super().__init__()
#         self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
#         self.bn = nn.BatchNorm2d(c2)
#         self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

#     def forward(self, x):
#         """Apply convolution, batch normalization and activation to input tensor."""
#         return self.act(self.bn(self.conv(x)))

#     def forward_fuse(self, x):
#         """Perform transposed convolution of 2D data."""
#         return self.act(self.conv(x))

# class Bottleneck_SSA(nn.Module):
#     """Standard bottleneck."""

#     def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
#         """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
#         expansion.
#         """
#         super().__init__()
#         c_ = int(c2 * e)  # hidden channels
#         self.cv1 = Conv(c1, c_, k[0], 1)
#         self.cv2 = Conv(c_, c2, k[1], 1, g=g)
#         self.add = shortcut and c1 == c2
#         self.Attention = SSA(c2)

#     def forward(self, x):
#         """'forward()' applies the YOLO FPN to input data."""
#         return x + self.Attention(self.cv2(self.cv1(x))) if self.add else self.Attention(self.cv2(self.cv1(x)))


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math
# from timm.models.layers import trunc_normal_, DropPath


# # ============= 核心创新1: 降维注意力 =============
# class LightweightAttention(nn.Module):
#     """
#     降维注意力模块 - 将QKV投影到更低维度
    
#     创新点：
#     - Q,K,V降维到原始通道的1/2，减少75%的QKV参数
#     - 使用1×1卷积替代Linear，保持CNN格式
#     - 降低head_dim，减少注意力矩阵计算量
#     """
#     def __init__(self, dim, num_heads=4, qkv_ratio=0.5, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         # 🔧 修复：确保reduced_dim足够大，避免head_dim=0
#         self.reduced_dim = max(int(dim * qkv_ratio), num_heads * 2)  # 至少是num_heads的2倍
#         self.num_heads = min(num_heads, self.reduced_dim // 2)  # 确保head_dim >= 2
#         head_dim = self.reduced_dim // self.num_heads
#         assert head_dim > 0, f"head_dim must be > 0, got dim={dim}, reduced_dim={self.reduced_dim}, num_heads={self.num_heads}"
#         self.scale = qk_scale or head_dim ** -0.5
        
#         # 创新：使用1×1卷积生成QKV（CNN友好）
#         self.qkv = nn.Sequential(
#             nn.Conv2d(dim, self.reduced_dim * 3, 1, bias=False),
#             nn.BatchNorm2d(self.reduced_dim * 3)
#         )
        
#         self.attn_drop = nn.Dropout(attn_drop)
        
#         # 输出投影
#         self.proj = nn.Sequential(
#             nn.Conv2d(self.reduced_dim, dim, 1, bias=False),
#             nn.BatchNorm2d(dim)
#         )
#         self.proj_drop = nn.Dropout(proj_drop)

#     def forward(self, x):
#         """
#         x: [B*num_blocks, C, block_size, block_size]
#         """
#         B, C, H, W = x.shape
#         N = H * W
        
#         # 生成降维的QKV
#         qkv = self.qkv(x)  # [B, 3*reduced_dim, H, W]
#         qkv = qkv.flatten(2).transpose(1, 2)  # [B, N, 3*reduced_dim]
#         qkv = qkv.reshape(B, N, 3, self.num_heads, self.reduced_dim // self.num_heads)
#         qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        
#         q, k, v = qkv[0], qkv[1], qkv[2]
        
#         # 标准注意力计算
#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         attn = attn.softmax(dim=-1)
#         attn = self.attn_drop(attn)
        
#         x = (attn @ v).transpose(1, 2).reshape(B, N, self.reduced_dim)
#         x = x.transpose(1, 2).reshape(B, self.reduced_dim, H, W)
        
#         # 投影回原始维度
#         x = self.proj(x)
#         x = self.proj_drop(x)
        
#         return x


# # ============= 核心创新2: 极简MLP =============
# class UltraLightMLP(nn.Module):
#     """
#     极简MLP - 使用深度可分离卷积替代Linear
    
#     创新点：
#     - 完全去除Linear层，使用DWConv+PWConv
#     - Inverted Residual结构：PWConv(升维) -> DWConv -> PWConv(降维)
#     - 参数量减少约80%
#     """
#     def __init__(self, in_features, hidden_ratio=2.0, act_layer=nn.GELU, drop=0.):
#         super().__init__()
#         hidden_features = int(in_features * hidden_ratio)
        
#         # Inverted Residual MLP
#         self.pwconv1 = nn.Conv2d(in_features, hidden_features, 1)
#         self.bn1 = nn.BatchNorm2d(hidden_features)
#         self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, padding=1, groups=hidden_features)
#         self.bn2 = nn.BatchNorm2d(hidden_features)
#         self.pwconv2 = nn.Conv2d(hidden_features, in_features, 1)
#         self.bn3 = nn.BatchNorm2d(in_features)
        
#         self.act = act_layer()
#         self.drop = nn.Dropout(drop)
        
#     def forward(self, x):
#         """x: [B, C, H, W]"""
#         x = self.pwconv1(x)
#         x = self.bn1(x)
#         x = self.act(x)
        
#         x = self.dwconv(x)
#         x = self.bn2(x)
#         x = self.act(x)
#         x = self.drop(x)
        
#         x = self.pwconv2(x)
#         x = self.bn3(x)
#         x = self.drop(x)
        
#         return x


# # ============= 核心创新3: 跨块信息流动 =============
# class CrossBlockInteraction(nn.Module):
#     """
#     跨块轻量交互模块
    
#     创新点：
#     - 在块间添加轻量卷积，弥补局部注意力的全局信息损失
#     - 使用3×3深度可分离卷积跨越相邻块边界
#     - 可学习的融合权重alpha，自适应调节跨块信息量
#     - 极少的额外计算量（<1% FLOPs）
#     """
#     def __init__(self, dim):
#         super().__init__()
#         # 深度可分离卷积实现跨块交互
#         self.cross_conv = nn.Sequential(
#             nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),  # 深度卷积
#             nn.BatchNorm2d(dim),
#             nn.Conv2d(dim, dim, 1, bias=False),  # 点卷积
#             nn.BatchNorm2d(dim)
#         )
        
#         # 可学习的融合权重（初始化为小值，避免过度补偿）
#         self.alpha = nn.Parameter(torch.tensor(0.1))
        
#     def forward(self, x):
#         """x: [B, C, H, W] - 原始空间大小（未分块）"""
#         return x + self.alpha * self.cross_conv(x)


# # ============= 主模块: LCSA Block =============
# class SSA(nn.Module):
#     """
#     Lightweight Compensatory Sparse Attention Block
    
#     完整的轻量化补偿稀疏注意力模块
    
#     参数对比（256通道）：
#     - SSA: 729K参数, ~100M FLOPs
#     - LCSA: 218K参数, ~50M FLOPs
#     - 减少: 70%参数, 50%计算量
#     """
#     def __init__(self, dim, num_heads=4, sparse_size=4, mlp_ratio=2.0, qkv_ratio=0.5,
#                  qk_scale=None, drop=0., attn_drop=0., drop_path=0., 
#                  act_layer=nn.GELU, cross_block=True):
#         super().__init__()
        
#         # 位置编码（保留SSA的设计）
#         self.pos_embed = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        
#         # 归一化（使用BatchNorm替代LayerNorm，在CNN中更高效）
#         self.norm1 = nn.BatchNorm2d(dim)
        
#         # 核心创新1: 轻量注意力
#         self.attn = LightweightAttention(
#             dim, num_heads=num_heads, qkv_ratio=qkv_ratio, 
#             qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop
#         )
        
#         # 核心创新2: 极简MLP
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = nn.BatchNorm2d(dim)
#         self.mlp = UltraLightMLP(in_features=dim, hidden_ratio=mlp_ratio, 
#                                   act_layer=act_layer, drop=drop)
        
#         # 核心创新3: 跨块交互
#         self.cross_block = CrossBlockInteraction(dim) if cross_block else nn.Identity()
        
#         self.sparse_size = sparse_size
        
#         # 可学习的残差缩放（重要！避免训练早期不稳定）
#         self.gamma_1 = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.1, requires_grad=True)
#         self.gamma_2 = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.1, requires_grad=True)
        
#     def forward(self, x):
#         """x: [B, C, H, W]"""
#         B, C, H, W = x.shape
        
#         # 位置编码
#         x = x + self.pos_embed(x)
        
#         # 保存输入用于残差连接
#         shortcut = x
        
#         # === 稀疏注意力分支 ===
#         # 1. 分块稀疏化
#         x_sparse, H_orig, W_orig, Hp, Wp = self.alter_sparse(x, self.sparse_size)
        
#         # 2. 归一化
#         x_sparse = self.norm1(x_sparse)
        
#         # 3. 轻量注意力
#         x_sparse = self.attn(x_sparse)
        
#         # 4. 还原空间结构
#         x_attn = self.alter_unsparse(x_sparse, H_orig, W_orig, Hp, Wp)
        
#         # 5. 残差连接
#         x = shortcut + self.drop_path(self.gamma_1 * x_attn)
        
#         # === 跨块交互（补偿全局信息） ===
#         x = self.cross_block(x)
        
#         # === MLP分支 ===
#         x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        
#         return x
    
#     def alter_sparse(self, x, sparse_size):
#         """改进的分块函数 - 直接在Conv格式操作"""
#         B, C, H, W = x.shape
        
#         # 计算padding
#         pad_h = (sparse_size - H % sparse_size) % sparse_size
#         pad_w = (sparse_size - W % sparse_size) % sparse_size
        
#         if pad_h > 0 or pad_w > 0:
#             x = F.pad(x, (0, pad_w, 0, pad_h))
        
#         Hp, Wp = H + pad_h, W + pad_w
        
#         # 重排为块格式
#         x = x.reshape(B, C, Hp // sparse_size, sparse_size, Wp // sparse_size, sparse_size)
#         x = x.permute(0, 2, 4, 1, 3, 5).contiguous()  # [B, num_h, num_w, C, s, s]
#         x = x.reshape(-1, C, sparse_size, sparse_size)  # [B*num_blocks, C, s, s]
        
#         return x, H, W, Hp, Wp
    
#     def alter_unsparse(self, x, H, W, Hp, Wp):
#         """改进的还原函数 - 修复尺寸不匹配问题"""
#         sparse_size = int(math.sqrt(x.shape[2] * x.shape[3]))
#         B_blocks, C, _, _ = x.shape
        
#         # 🔧 修复：正确处理Hp和Wp可能不同的情况
#         num_h = Hp // sparse_size
#         num_w = Wp // sparse_size
#         B = B_blocks // (num_h * num_w)
        
#         # 重组回原始空间
#         x = x.reshape(B, num_h, num_w, C, sparse_size, sparse_size)
#         x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
#         x = x.reshape(B, C, Hp, Wp)  # 使用Hp和Wp而不是Hp, Hp
        
#         # 裁剪到原始大小
#         if Hp > H or Wp > W:
#             x = x[:, :, :H, :W].contiguous()
        
#         return x
class SpatialReconstructionCompensation(nn.Module):
    """
    空间重构补偿单元 (SRC) - 修复版
    
    创新点：
    1. 不是简单的空间注意力，而是基于冗余重构的空间补偿
    2. 分析空间位置的冗余性，用重要位置补偿次要位置
    3. 多尺度空间信息融合，增强细节表达
    """
    def __init__(self, channels, reduction=16, scales=[1, 3, 5]):
        super().__init__()
        self.channels = channels
        self.scales = scales
        
        # 🔧 修复：确保通道数能够被正确分组
        self.scale_channels = max(1, channels // len(scales))  # 每个尺度的通道数
        self.total_scale_channels = self.scale_channels * len(scales)
        
        # 多尺度空间特征提取
        self.multi_scale_convs = nn.ModuleList()
        for scale in scales:
            if scale == 1:
                conv = nn.Identity()
            else:
                # 修复：使用固定的通道数，避免分组问题
                conv = nn.Conv2d(self.scale_channels, self.scale_channels, 
                               kernel_size=scale, padding=scale//2, 
                               groups=max(1, self.scale_channels), bias=False)
            self.multi_scale_convs.append(conv)
        
        # 如果总的尺度通道数与原始通道数不匹配，添加调整层
        if self.total_scale_channels != channels:
            self.channel_adjust = nn.Conv2d(self.total_scale_channels, channels, 1, bias=False)
        else:
            self.channel_adjust = nn.Identity()
        
        # 空间冗余分析
        reduction_channels = max(1, channels // reduction)
        self.spatial_redundancy_analyzer = nn.Sequential(
            nn.Conv2d(channels, reduction_channels, 1, bias=False),
            nn.BatchNorm2d(reduction_channels),
            nn.SiLU(),
            nn.Conv2d(reduction_channels, reduction_channels, 3, 
                     padding=1, groups=max(1, reduction_channels), bias=False),
            nn.BatchNorm2d(reduction_channels),
            nn.SiLU(),
            nn.Conv2d(reduction_channels, 1, 1, bias=False)
        )
        
        # 空间重构补偿
        self.spatial_reconstructor = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=max(1, channels), bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        
        # 自适应补偿强度
        self.compensation_strength = nn.Parameter(torch.tensor(0.3))
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # === 多尺度空间特征提取 ===
        if len(self.scales) > 1:
            scale_features = []
            
            for i, (scale, conv) in enumerate(zip(self.scales, self.multi_scale_convs)):
                start_idx = i * self.scale_channels
                end_idx = min(start_idx + self.scale_channels, C)
                
                if scale == 1:
                    feat = x[:, start_idx:end_idx]
                else:
                    input_feat = x[:, start_idx:end_idx]
                    feat = conv(input_feat)
                scale_features.append(feat)
            
            # 拼接多尺度特征
            multi_scale_x = torch.cat(scale_features, dim=1)
            # 调整通道数
            multi_scale_x = self.channel_adjust(multi_scale_x)
        else:
            multi_scale_x = x
        
        # === 空间冗余分析 ===
        spatial_redundancy_map = self.spatial_redundancy_analyzer(x)  # [B, 1, H, W]
        spatial_importance = torch.sigmoid(spatial_redundancy_map)
        
        # === 空间重构补偿 ===
        # 基于重要性进行空间加权
        weighted_features = multi_scale_x * spatial_importance
        
        # 空间重构
        reconstructed_features = self.spatial_reconstructor(weighted_features)
        
        # === 自适应补偿融合 ===
        strength = torch.sigmoid(self.compensation_strength)
        compensated_features = x + strength * reconstructed_features
        
        return compensated_features


class ChannelReconstructionCompensation(nn.Module):
    """
    通道重构补偿单元 (CRC) - 修复版
    """
    def __init__(self, channels, reduction=16, groups=4):
        super().__init__()
        self.channels = channels
        # 🔧 修复：确保分组数合理
        self.groups = min(groups, channels)  # 分组数不能超过通道数
        self.group_channels = max(1, channels // self.groups)
        
        # 全局通道重要性分析
        reduction_channels = max(1, channels // reduction)
        self.global_channel_analyzer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduction_channels, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(reduction_channels, channels, 1, bias=False)
        )
        
        # 通道分组重构
        self.group_reconstructors = nn.ModuleList()
        for _ in range(self.groups):
            reconstructor = nn.Sequential(
                nn.Conv2d(self.group_channels, self.group_channels * 2, 1, bias=False),
                nn.BatchNorm2d(self.group_channels * 2),
                nn.SiLU(),
                nn.Conv2d(self.group_channels * 2, self.group_channels * 2, 3, 
                         padding=1, groups=max(1, self.group_channels * 2), bias=False),
                nn.BatchNorm2d(self.group_channels * 2),
                nn.SiLU(),
                nn.Conv2d(self.group_channels * 2, self.group_channels, 1, bias=False),
                nn.BatchNorm2d(self.group_channels)
            )
            self.group_reconstructors.append(reconstructor)
        
        # 跨组信息交换
        self.cross_group_exchange = nn.Sequential(
            nn.Conv2d(channels, channels, 1, groups=self.groups, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        
        # 自适应补偿权重
        self.compensation_weights = nn.Parameter(torch.ones(self.groups) / self.groups)
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # === 全局通道重要性分析 ===
        global_channel_importance = self.global_channel_analyzer(x)  # [B, C, 1, 1]
        channel_weights = torch.sigmoid(global_channel_importance)
        
        # 通道加权
        weighted_x = x * channel_weights
        
        # === 通道分组重构 ===
        group_features = []
        for i, reconstructor in enumerate(self.group_reconstructors):
            start_idx = i * self.group_channels
            end_idx = min(start_idx + self.group_channels, C)
            
            if end_idx > start_idx:  # 确保有有效的通道
                group_input = weighted_x[:, start_idx:end_idx]
                group_output = reconstructor(group_input)
                group_features.append(group_output)
        
        # 拼接分组特征
        if group_features:
            grouped_features = torch.cat(group_features, dim=1)
            
            # 如果拼接后的通道数不匹配，进行调整
            if grouped_features.shape[1] != C:
                # 简单的通道调整
                if grouped_features.shape[1] < C:
                    # 通道数不足，进行padding
                    padding = C - grouped_features.shape[1]
                    grouped_features = F.pad(grouped_features, (0, 0, 0, 0, 0, padding))
                else:
                    # 通道数过多，进行截取
                    grouped_features = grouped_features[:, :C]
        else:
            grouped_features = weighted_x
        
        # === 跨组信息交换 ===
        exchanged_features = self.cross_group_exchange(grouped_features)
        
        # === 自适应补偿融合 ===
        weights = F.softmax(self.compensation_weights, dim=0)
        
        # 简化的补偿计算
        compensation = exchanged_features - x
        
        # 残差连接
        compensated_features = x + compensation * 0.1  # 添加小的权重避免过度补偿
        
        return compensated_features


class SSA(nn.Module):
    """
    空间-通道双重重构补偿模块 (SCDRC)
    
    核心创新：
    1. 空间重构补偿：基于空间冗余分析的多尺度空间补偿
    2. 通道重构补偿：基于通道分组的智能通道功能补偿
    3. 双重协同：空间和通道补偿相互增强
    4. 自适应平衡：动态调整空间和通道补偿的权重
    
    与CBAM的区别：
    - CBAM：简单的注意力加权
    - SCDRC：基于冗余分析的重构补偿，更加智能和有效
    
    适用场景：
    - P2层64通道特征的信息补偿
    - 任何需要在轻量化后进行信息恢复的场景
    """
    
    def __init__(self, 
                 channels, 
                 spatial_reduction=16, 
                 channel_reduction=16,
                 spatial_scales=[1, 3, 5],
                 channel_groups=4,
                 fusion_mode='parallel'):
        super().__init__()
        
        self.channels = channels
        self.fusion_mode = fusion_mode
        
        # 空间重构补偿单元
        self.spatial_compensation = SpatialReconstructionCompensation(
            channels, reduction=spatial_reduction, scales=spatial_scales
        )
        
        # 通道重构补偿单元
        self.channel_compensation = ChannelReconstructionCompensation(
            channels, reduction=channel_reduction, groups=channel_groups
        )
        
        # 双重补偿融合
        if fusion_mode == 'adaptive':
            self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
            self.fusion_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels * 2, channels // 4, 1),
                nn.SiLU(),
                nn.Conv2d(channels // 4, 2, 1),
                nn.Softmax(dim=1)
            )
        elif fusion_mode == 'sequential':
            # 顺序处理：先空间后通道
            pass
        elif fusion_mode == 'parallel':
            # 并行处理后融合
            self.parallel_fusion = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.SiLU()
            )
        
        # 最终补偿强度控制
        self.global_compensation_gate = nn.Parameter(torch.tensor(0.3))
        
    def forward(self, x):
        """
        x: [B, C, H, W] 输入特征图 (P2层的64通道特征)
        返回: [B, C, H, W] 双重补偿后的特征图
        """
        B, C, H, W = x.shape
        shortcut = x
        
        if self.fusion_mode == 'sequential':
            # === 顺序模式：先空间后通道 ===
            x_spatial = self.spatial_compensation(x)
            x_dual = self.channel_compensation(x_spatial)
            
        elif self.fusion_mode == 'parallel':
            # === 并行模式：同时处理后融合 ===
            x_spatial = self.spatial_compensation(x)
            x_channel = self.channel_compensation(x)
            
            # 并行融合
            combined = torch.cat([x_spatial, x_channel], dim=1)
            x_dual = self.parallel_fusion(combined)
            
        else:  # adaptive
            # === 自适应模式：动态权重融合 ===
            x_spatial = self.spatial_compensation(x)
            x_channel = self.channel_compensation(x)
            
            # 计算自适应权重
            combined_for_gate = torch.cat([x_spatial, x_channel], dim=1)
            adaptive_weights = self.fusion_gate(combined_for_gate)  # [B, 2, 1, 1]
            
            # 自适应加权融合
            x_dual = (adaptive_weights[:, 0:1] * x_spatial + 
                     adaptive_weights[:, 1:2] * x_channel)
        
        # === 全局补偿控制 ===
        global_gate = torch.sigmoid(self.global_compensation_gate)
        output = shortcut + global_gate * (x_dual - shortcut)
        
        return output
