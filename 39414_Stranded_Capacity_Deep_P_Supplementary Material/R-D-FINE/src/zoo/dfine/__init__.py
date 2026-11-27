"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

from .dfine import DFINE
from .dfine_criterion import DFINECriterion
from .dfine_decoder import DFINETransformer
from .hybrid_encoder import HybridEncoder
from .matcher import HungarianMatcher
from .postprocessor import DFINEPostProcessor
from .scale_aware_postprocessor import ScaleAwareNMSPostProcessor  # 添加新的后处理器


from .learned_postprocessor import LearnableScaleAwareNMSPostProcessor  # 添加可学习NMS后处理器