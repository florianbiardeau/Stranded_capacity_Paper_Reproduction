"""
Scale-Aware NMS PostProcessor for D-FINE
针对不同尺寸目标的智能NMS处理器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from ...core import register

__all__ = ["ScaleAwareNMSPostProcessor"]


def mod(a, b):
    out = a - a // b * b
    return out


@register()
class ScaleAwareNMSPostProcessor(nn.Module):
    """
    尺度感知的NMS后处理器
    
    功能：
    1. 小目标 (<32x32): 不使用NMS，保持原有检测
    2. 中等目标 (32x32-96x96): 使用中等强度NMS (IoU=0.6)
    3. 大目标 (>96x96): 使用强NMS (IoU=0.7)，减少重复检测
    """
    
    __share__ = ["num_classes", "use_focal_loss", "num_top_queries", "remap_mscoco_category"]

    def __init__(
        self, 
        num_classes=80, 
        use_focal_loss=True, 
        num_top_queries=300, 
        remap_mscoco_category=False,
        # 尺度分类阈值
        small_threshold=32,      # 小目标阈值 (32x32像素)
        medium_threshold=96,     # 中等目标阈值 (96x96像素)
        # 不同尺度的NMS阈值
        small_iou_threshold=0.0,    # 小目标不使用NMS
        medium_iou_threshold=0.6,   # 中等目标NMS阈值
        large_iou_threshold=0.7,    # 大目标NMS阈值
        # 置信度阈值
        score_threshold=0.3,
        # 是否启用渐进式NMS
        progressive_nms=True,
        confidence_decay=0.8,
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.deploy_mode = False
        
        # 尺度分类参数
        self.small_threshold = small_threshold
        self.medium_threshold = medium_threshold
        
        # NMS参数
        self.small_iou_threshold = small_iou_threshold
        self.medium_iou_threshold = medium_iou_threshold
        self.large_iou_threshold = large_iou_threshold
        self.score_threshold = score_threshold
        
        # 高级NMS参数
        self.progressive_nms = progressive_nms
        self.confidence_decay = confidence_decay

    def extra_repr(self) -> str:
        return (f"use_focal_loss={self.use_focal_loss}, "
                f"num_classes={self.num_classes}, "
                f"num_top_queries={self.num_top_queries}, "
                f"scale_thresholds=({self.small_threshold}, {self.medium_threshold})")

    def calculate_box_areas(self, boxes):
        """计算检测框面积"""
        # boxes format: [x1, y1, x2, y2]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return areas

    def classify_by_scale(self, boxes):
        """根据尺寸分类检测框"""
        areas = self.calculate_box_areas(boxes)
        
        # 计算等效边长 (假设正方形)
        side_lengths = torch.sqrt(areas)
        
        small_mask = side_lengths < self.small_threshold
        medium_mask = (side_lengths >= self.small_threshold) & (side_lengths < self.medium_threshold)
        large_mask = side_lengths >= self.medium_threshold
        
        return small_mask, medium_mask, large_mask

    def apply_scale_aware_nms(self, boxes, scores, labels):
        """应用尺度感知的NMS"""
        if len(boxes) == 0:
            return torch.empty(0, dtype=torch.long, device=boxes.device)
        
        # 分类检测框
        small_mask, medium_mask, large_mask = self.classify_by_scale(boxes)
        
        # 存储所有保留的索引
        all_keep_indices = []
        
        # 1. 小目标：不使用NMS，直接保留
        if small_mask.any():
            small_indices = torch.where(small_mask)[0]
            all_keep_indices.append(small_indices)
            
        # 2. 中等目标：使用中等强度NMS
        if medium_mask.any():
            medium_indices = torch.where(medium_mask)[0]
            medium_boxes = boxes[medium_indices]
            medium_scores = scores[medium_indices]
            medium_labels = labels[medium_indices]
            
            if self.progressive_nms:
                medium_keep = self.progressive_nms_by_class(
                    medium_boxes, medium_scores, medium_labels, 
                    self.medium_iou_threshold
                )
            else:
                medium_keep = torchvision.ops.batched_nms(
                    medium_boxes, medium_scores, medium_labels, 
                    self.medium_iou_threshold
                )
            
            all_keep_indices.append(medium_indices[medium_keep])
        
        # 3. 大目标：使用强NMS，减少重复检测
        if large_mask.any():
            large_indices = torch.where(large_mask)[0]
            large_boxes = boxes[large_indices]
            large_scores = scores[large_indices]
            large_labels = labels[large_indices]
            
            if self.progressive_nms:
                large_keep = self.progressive_nms_by_class(
                    large_boxes, large_scores, large_labels, 
                    self.large_iou_threshold
                )
            else:
                large_keep = torchvision.ops.batched_nms(
                    large_boxes, large_scores, large_labels, 
                    self.large_iou_threshold
                )
            
            all_keep_indices.append(large_indices[large_keep])
        
        # 合并所有保留的索引
        if all_keep_indices:
            final_keep = torch.cat(all_keep_indices)
            # 按置信度排序
            final_scores = scores[final_keep]
            sorted_indices = torch.argsort(final_scores, descending=True)
            final_keep = final_keep[sorted_indices]
        else:
            final_keep = torch.empty(0, dtype=torch.long, device=boxes.device)
        
        return final_keep

    def progressive_nms_by_class(self, boxes, scores, labels, iou_threshold):
        """渐进式NMS，逐步降低置信度"""
        if len(boxes) == 0:
            return torch.empty(0, dtype=torch.long, device=boxes.device)
        
        # 按类别分组处理
        unique_labels = torch.unique(labels)
        all_keep = []
        
        for label in unique_labels:
            class_mask = labels == label
            class_boxes = boxes[class_mask]
            class_scores = scores[class_mask]
            class_indices = torch.where(class_mask)[0]
            
            if len(class_boxes) <= 1:
                all_keep.append(class_indices)
                continue
            
            # 对该类别应用渐进式NMS
            class_keep = self.progressive_nms_single_class(
                class_boxes, class_scores, iou_threshold
            )
            all_keep.append(class_indices[class_keep])
        
        if all_keep:
            return torch.cat(all_keep)
        else:
            return torch.empty(0, dtype=torch.long, device=boxes.device)

    def progressive_nms_single_class(self, boxes, scores, iou_threshold):
        """单类别的渐进式NMS"""
        # 按置信度排序
        sorted_indices = torch.argsort(scores, descending=True)
        keep = []
        
        for i, idx in enumerate(sorted_indices):
            if len(keep) == 0:
                keep.append(idx.item())
                continue
            
            current_box = boxes[idx:idx+1]
            kept_boxes = boxes[torch.tensor(keep, device=boxes.device)]
            
            # 计算IoU
            ious = torchvision.ops.box_iou(current_box, kept_boxes)[0]
            
            # 动态调整阈值：置信度越低，要求越严格
            current_score = scores[idx]
            adaptive_threshold = iou_threshold * (current_score.item() ** 0.5)
            
            # 如果与所有已保留框的IoU都小于阈值，则保留
            if ious.max() < adaptive_threshold:
                keep.append(idx.item())
        
        return torch.tensor(keep, dtype=torch.long, device=boxes.device)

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

        # TODO for onnx export
        if self.deploy_mode:
            return labels, boxes, scores

        # TODO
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
                # 如果没有有效检测，返回空结果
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
            
            # 应用尺度感知NMS
            keep = self.apply_scale_aware_nms(valid_boxes, valid_scores, valid_labels)
            
            result = dict(
                labels=valid_labels[keep], 
                boxes=valid_boxes[keep], 
                scores=valid_scores[keep]
            )
            results.append(result)

        return results

    def deploy(self):
        self.eval()
        self.deploy_mode = True
        return self