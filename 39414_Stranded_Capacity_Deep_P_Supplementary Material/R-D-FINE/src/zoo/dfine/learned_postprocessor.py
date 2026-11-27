"""
Learnable Scale-Aware NMS PostProcessor for D-FINE
可学习的尺度感知NMS后处理器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math

from ...core import register

__all__ = ["LearnableScaleAwareNMSPostProcessor"]


def mod(a, b):
    out = a - a // b * b
    return out


class LearnableThresholdGenerator(nn.Module):
    """可学习的边界阈值生成器"""
    
    def __init__(self, init_small_threshold=32.0, init_medium_threshold=96.0):
        super().__init__()
        # 可学习的尺度分界点 (使用log空间以确保正值和稳定性)
        self.log_small_threshold = nn.Parameter(torch.log(torch.tensor(init_small_threshold)))
        self.log_medium_threshold = nn.Parameter(torch.log(torch.tensor(init_medium_threshold)))
        
        # 可学习的基础IoU阈值 (使用sigmoid确保在[0,1]范围内)
        self.small_iou_logit = nn.Parameter(torch.logit(torch.tensor(0.1)))  # 小目标宽松
        self.medium_iou_logit = nn.Parameter(torch.logit(torch.tensor(0.6)))  # 中等目标
        self.large_iou_logit = nn.Parameter(torch.logit(torch.tensor(0.7)))   # 大目标严格
        
        # 置信度和尺寸调节因子
        self.alpha = nn.Parameter(torch.tensor(0.2))  # 尺寸权重因子
        self.beta = nn.Parameter(torch.tensor(0.5))   # 置信度权重因子
        
    def forward(self):
        """返回当前的阈值参数"""
        small_threshold = torch.exp(self.log_small_threshold)
        medium_threshold = torch.exp(self.log_medium_threshold)
        
        # 确保 small_threshold < medium_threshold
        medium_threshold = torch.max(medium_threshold, small_threshold + 1.0)
        
        small_iou = torch.sigmoid(self.small_iou_logit)
        medium_iou = torch.sigmoid(self.medium_iou_logit)
        large_iou = torch.sigmoid(self.large_iou_logit)
        
        return {
            'small_threshold': small_threshold,
            'medium_threshold': medium_threshold,
            'small_iou_threshold': small_iou,
            'medium_iou_threshold': medium_iou,
            'large_iou_threshold': large_iou,
            'alpha': self.alpha,
            'beta': self.beta
        }


@register()
class LearnableScaleAwareNMSPostProcessor(nn.Module):
    """
    可学习的尺度感知NMS后处理器
    
    创新点：
    1. 可学习的尺度分界点和IoU阈值
    2. 置信度引导的渐进式抑制机制
    3. 动态自适应阈值调整
    """
    
    __share__ = ["num_classes", "use_focal_loss", "num_top_queries", "remap_mscoco_category"]

    def __init__(
        self, 
        num_classes=80, 
        use_focal_loss=True, 
        num_top_queries=300, 
        remap_mscoco_category=False,
        # 初始化参数
        init_small_threshold=32.0,
        init_medium_threshold=96.0,
        score_threshold=0.3,
        # 渐进式NMS参数
        progressive_nms=True,
        confidence_decay=0.8,
        # 学习率相关
        threshold_lr_multiplier=0.1,  # 阈值参数的学习率倍数
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False
        
        # 可学习的阈值生成器
        self.threshold_generator = LearnableThresholdGenerator(
            init_small_threshold, init_medium_threshold
        )
        
        # 固定参数
        self.score_threshold = score_threshold
        self.progressive_nms = progressive_nms
        self.confidence_decay = confidence_decay
        self.threshold_lr_multiplier = threshold_lr_multiplier
        
        # 统计信息用于自适应学习
        self.register_buffer('scale_stats', torch.zeros(3))  # [small, medium, large] 计数
        self.register_buffer('update_count', torch.tensor(0))

    def extra_repr(self) -> str:
        thresholds = self.threshold_generator()
        return (f"use_focal_loss={self.use_focal_loss}, "
                f"num_classes={self.num_classes}, "
                f"learnable_thresholds=({thresholds['small_threshold']:.1f}, "
                f"{thresholds['medium_threshold']:.1f})")

    def calculate_box_areas(self, boxes):
        """计算检测框面积"""
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return torch.clamp(areas, min=1e-6)  # 避免除零错误

    def classify_by_scale(self, boxes):
        """根据可学习阈值分类检测框"""
        areas = self.calculate_box_areas(boxes)
        side_lengths = torch.sqrt(areas)
        
        # 获取当前的可学习阈值
        thresholds = self.threshold_generator()
        small_thresh = thresholds['small_threshold']
        medium_thresh = thresholds['medium_threshold']
        
        small_mask = side_lengths < small_thresh
        medium_mask = (side_lengths >= small_thresh) & (side_lengths < medium_thresh)
        large_mask = side_lengths >= medium_thresh
        
        # 更新统计信息 (用于监控和调试)
        if self.training:
            self.scale_stats[0] += small_mask.sum().float()
            self.scale_stats[1] += medium_mask.sum().float()
            self.scale_stats[2] += large_mask.sum().float()
            self.update_count += 1
        
        return small_mask, medium_mask, large_mask, side_lengths

    def compute_dynamic_threshold(self, base_iou, side_lengths, scores, alpha, beta):
        """
        计算动态IoU阈值
        公式: τ_i = τ^{(c_i)} · (s_i)^α · (p̂_i)^β
        """
        # 归一化尺寸 (避免数值不稳定)
        normalized_sizes = side_lengths / 100.0  # 归一化到合理范围
        size_factor = torch.pow(normalized_sizes, alpha)
        
        # 置信度因子
        confidence_factor = torch.pow(scores, beta)
        
        # 动态阈值
        dynamic_thresholds = base_iou * size_factor * confidence_factor
        
        # 限制在合理范围内
        dynamic_thresholds = torch.clamp(dynamic_thresholds, min=0.1, max=0.9)
        
        return dynamic_thresholds

    def adaptive_nms_single_class(self, boxes, scores, side_lengths, base_iou_threshold, alpha, beta):
        """自适应单类别NMS"""
        if len(boxes) <= 1:
            return torch.arange(len(boxes), device=boxes.device)
        
        # 按置信度排序
        sorted_indices = torch.argsort(scores, descending=True)
        keep = []
        
        for i, idx in enumerate(sorted_indices):
            if len(keep) == 0:
                keep.append(idx.item())
                continue
            
            current_box = boxes[idx:idx+1]
            current_score = scores[idx]
            current_size = side_lengths[idx]
            
            # 获取已保留的框
            keep_tensor = torch.tensor(keep, device=boxes.device)
            kept_boxes = boxes[keep_tensor]
            
            # 计算IoU
            ious = torchvision.ops.box_iou(current_box, kept_boxes)[0]
            
            # 计算动态阈值
            dynamic_threshold = self.compute_dynamic_threshold(
                base_iou_threshold, current_size.unsqueeze(0), 
                current_score.unsqueeze(0), alpha, beta
            )[0]
            
            # 决定是否保留
            if ious.max() < dynamic_threshold:
                keep.append(idx.item())
        
        return torch.tensor(keep, dtype=torch.long, device=boxes.device)

    def apply_scale_aware_nms(self, boxes, scores, labels):
        """应用可学习的尺度感知NMS"""
        if len(boxes) == 0:
            return torch.empty(0, dtype=torch.long, device=boxes.device)
        
        # 获取当前阈值参数
        thresholds = self.threshold_generator()
        
        # 分类检测框
        small_mask, medium_mask, large_mask, side_lengths = self.classify_by_scale(boxes)
        
        all_keep_indices = []
        
        # 1. 小目标处理
        if small_mask.any():
            small_indices = torch.where(small_mask)[0]
            small_boxes = boxes[small_indices]
            small_scores = scores[small_indices]
            small_labels = labels[small_indices]
            small_sizes = side_lengths[small_indices]
            
            # 对小目标也应用轻量NMS，但使用更宽松的阈值
            if self.progressive_nms and len(small_boxes) > 1:
                unique_labels = torch.unique(small_labels)
                small_keep = []
                
                for label in unique_labels:
                    label_mask = small_labels == label
                    if label_mask.sum() <= 1:
                        small_keep.append(torch.where(label_mask)[0])
                        continue
                        
                    label_indices = torch.where(label_mask)[0]
                    label_boxes = small_boxes[label_indices]
                    label_scores = small_scores[label_indices]
                    label_sizes = small_sizes[label_indices]
                    
                    class_keep = self.adaptive_nms_single_class(
                        label_boxes, label_scores, label_sizes,
                        thresholds['small_iou_threshold'],
                        thresholds['alpha'], thresholds['beta']
                    )
                    small_keep.append(label_indices[class_keep])
                
                if small_keep:
                    small_final_keep = torch.cat(small_keep)
                    all_keep_indices.append(small_indices[small_final_keep])
            else:
                all_keep_indices.append(small_indices)
        
        # 2. 中等目标处理
        if medium_mask.any():
            medium_indices = torch.where(medium_mask)[0]
            medium_boxes = boxes[medium_indices]
            medium_scores = scores[medium_indices]
            medium_labels = labels[medium_indices]
            medium_sizes = side_lengths[medium_indices]
            
            unique_labels = torch.unique(medium_labels)
            medium_keep = []
            
            for label in unique_labels:
                label_mask = medium_labels == label
                if label_mask.sum() <= 1:
                    medium_keep.append(torch.where(label_mask)[0])
                    continue
                    
                label_indices = torch.where(label_mask)[0]
                label_boxes = medium_boxes[label_indices]
                label_scores = medium_scores[label_indices]
                label_sizes = medium_sizes[label_indices]
                
                class_keep = self.adaptive_nms_single_class(
                    label_boxes, label_scores, label_sizes,
                    thresholds['medium_iou_threshold'],
                    thresholds['alpha'], thresholds['beta']
                )
                medium_keep.append(label_indices[class_keep])
            
            if medium_keep:
                medium_final_keep = torch.cat(medium_keep)
                all_keep_indices.append(medium_indices[medium_final_keep])
        
        # 3. 大目标处理
        if large_mask.any():
            large_indices = torch.where(large_mask)[0]
            large_boxes = boxes[large_indices]
            large_scores = scores[large_indices]
            large_labels = labels[large_indices]
            large_sizes = side_lengths[large_indices]
            
            unique_labels = torch.unique(large_labels)
            large_keep = []
            
            for label in unique_labels:
                label_mask = large_labels == label
                if label_mask.sum() <= 1:
                    large_keep.append(torch.where(label_mask)[0])
                    continue
                    
                label_indices = torch.where(label_mask)[0]
                label_boxes = large_boxes[label_indices]
                label_scores = large_scores[label_indices]
                label_sizes = large_sizes[label_indices]
                
                class_keep = self.adaptive_nms_single_class(
                    label_boxes, label_scores, label_sizes,
                    thresholds['large_iou_threshold'],
                    thresholds['alpha'], thresholds['beta']
                )
                large_keep.append(label_indices[class_keep])
            
            if large_keep:
                large_final_keep = torch.cat(large_keep)
                all_keep_indices.append(large_indices[large_final_keep])
        
        # 合并结果
        if all_keep_indices:
            final_keep = torch.cat(all_keep_indices)
            final_scores = scores[final_keep]
            sorted_indices = torch.argsort(final_scores, descending=True)
            final_keep = final_keep[sorted_indices]
        else:
            final_keep = torch.empty(0, dtype=torch.long, device=boxes.device)
        
        return final_keep

    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
        
        # 格式转换和尺寸恢复
        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
        bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1)

        if self.use_focal_loss:
            scores = F.sigmoid(logits)
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, dim=-1)
            labels = mod(index, self.num_classes)
            index = index // self.num_classes
            boxes = bbox_pred.gather(
                dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1])
            )
        else:
            scores = F.softmax(logits)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=index)
                boxes = torch.gather(
                    boxes, dim=1, index=index.unsqueeze(-1).tile(1, 1, boxes.shape[-1])
                )

        if self.deploy_mode:
            return labels, boxes, scores

        if self.remap_mscoco_category:
            from ...data.dataset import mscoco_label2category
            labels = (
                torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])
                .to(boxes.device)
                .reshape(labels.shape)
            )

        results = []
        for lab, box, sco in zip(labels, boxes, scores):
            # 过滤低置信度检测
            valid_mask = sco > self.score_threshold
            if not valid_mask.any():
                result = dict(
                    labels=torch.empty(0, dtype=lab.dtype, device=lab.device),
                    boxes=torch.empty(0, 4, dtype=box.dtype, device=box.device),
                    scores=torch.empty(0, dtype=sco.dtype, device=sco.device)
                )
                results.append(result)
                continue
                
            valid_labels = lab[valid_mask]
            valid_boxes = box[valid_mask]
            valid_scores = sco[valid_mask]
            
            # 应用可学习的尺度感知NMS
            keep = self.apply_scale_aware_nms(valid_boxes, valid_scores, valid_labels)
            
            result = dict(
                labels=valid_labels[keep], 
                boxes=valid_boxes[keep], 
                scores=valid_scores[keep]
            )
            results.append(result)

        return results

    def get_threshold_parameters(self):
        """获取当前的阈值参数，用于监控和调试"""
        thresholds = self.threshold_generator()
        return {
            'small_threshold': thresholds['small_threshold'].item(),
            'medium_threshold': thresholds['medium_threshold'].item(),
            'small_iou': thresholds['small_iou_threshold'].item(),
            'medium_iou': thresholds['medium_iou_threshold'].item(),
            'large_iou': thresholds['large_iou_threshold'].item(),
            'alpha': thresholds['alpha'].item(),
            'beta': thresholds['beta'].item(),
            'scale_distribution': (self.scale_stats / (self.update_count + 1e-6)).tolist()
        }

    def deploy(self):
        self.eval()
        self.deploy_mode = True
        return self