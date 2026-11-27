"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import datetime
import json
import time

import torch
import cv2
import numpy as np

from ..misc import dist_utils, stats
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch


class DetSolver(BaseSolver):
    def fit(self):
        self.train()
        args = self.cfg
        metric_names = ["AP50:95", "AP50", "AP75", "APsmall", "APmedium", "APlarge"]

        if self.use_wandb:
            import wandb

            wandb.init(
                project=args.yaml_cfg["project_name"],
                name=args.yaml_cfg["exp_name"],
                config=args.yaml_cfg,
            )
            wandb.watch(self.model)

        n_parameters, model_stats = stats(self.cfg)
        print(model_stats)
        print("-" * 42 + "Start training" + "-" * 43)
        top1 = 0
        best_stat = {
            "epoch": -1,
        }
        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
            )
            for k in test_stats:
                best_stat["epoch"] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f"best_stat: {best_stat}")

        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        for epoch in range(start_epoch, args.epochs):
            self.train_dataloader.set_epoch(epoch)
            # self.train_dataloader.dataset.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                self.load_resume_state(str(self.output_dir / "best_stg1.pth"))
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                print(f"Refresh EMA at epoch {epoch} with decay {self.ema.decay}")

            train_stats = train_one_epoch(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                use_wandb=self.use_wandb,
            )

            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()

            self.last_epoch += 1

            if self.output_dir and epoch < self.train_dataloader.collate_fn.stop_epoch:
                checkpoint_paths = [self.output_dir / "last.pth"]
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
                epoch,
                self.use_wandb,
            )

            # TODO
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f"Test/{k}_{i}".format(k), v, epoch)

                if k in best_stat:
                    best_stat["epoch"] = (
                        epoch if test_stats[k][0] > best_stat[k] else best_stat["epoch"]
                    )
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat["epoch"] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat[k] > top1:
                    best_stat_print["epoch"] = epoch
                    top1 = best_stat[k]
                    if self.output_dir:
                        if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / "best_stg2.pth"
                            )
                        else:
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / "best_stg1.pth"
                            )

                best_stat_print[k] = max(best_stat[k], top1)
                print(f"best_stat: {best_stat_print}")  # global best

                if best_stat["epoch"] == epoch and self.output_dir:
                    if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        if test_stats[k][0] > top1:
                            top1 = test_stats[k][0]
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / "best_stg2.pth"
                            )
                    else:
                        top1 = max(test_stats[k][0], top1)
                        dist_utils.save_on_master(
                            self.state_dict(), self.output_dir / "best_stg1.pth"
                        )

                elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                    best_stat = {
                        "epoch": -1,
                    }
                    self.ema.decay -= 0.0001
                    self.load_resume_state(str(self.output_dir / "best_stg1.pth"))
                    print(f"Refresh EMA at epoch {epoch} with decay {self.ema.decay}")

            log_stats = {
                **{f"train_{k}": v for k, v in train_stats.items()},
                **{f"test_{k}": v for k, v in test_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }

            if self.use_wandb:
                wandb_logs = {}
                for idx, metric_name in enumerate(metric_names):
                    wandb_logs[f"metrics/{metric_name}"] = test_stats["coco_eval_bbox"][idx]
                wandb_logs["epoch"] = epoch
                wandb.log(wandb_logs)

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ["latest.pth"]
                        if epoch % 50 == 0:
                            filenames.append(f"{epoch:03}.pth")
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval["bbox"].eval,
                                self.output_dir / "eval" / name,
                            )

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print("Training time {}".format(total_time_str))
        
    def val(self):
        """验证方法"""
        self.eval()
        # 评估模型
        module = self.ema.module if self.ema else self.model
        
        # 创建保存可视化结果的目录
        vis_dir = self.output_dir / "visualizations"
        if dist_utils.is_main_process():
            vis_dir.mkdir(exist_ok=True)
        
        # 首先进行评估
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
            epoch=-1,
            use_wandb=False,
        )
        
        # 遍历验证数据集进行可视化    
        for batch_idx, batch in enumerate(self.val_dataloader):
            images = batch[0].to(self.device)
            targets = batch[1]  # 获取目标信息
            
            # 获取原始图像尺寸并移动到正确的设备
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0).to(self.device)
            
            # 获取模型预测结果
            outputs = module(images)
            
            # 对每张图片进行可视化
            for img_idx, img in enumerate(images):
                # 构建预测字典，确保维度正确并在正确的设备上
                pred = {
                    "pred_logits": outputs["pred_logits"][img_idx:img_idx+1].to(self.device),
                    "pred_boxes": outputs["pred_boxes"][img_idx:img_idx+1].to(self.device)
                }
                
                # 使用postprocessor处理预测结果
                processed_outputs = self.postprocessor(pred, orig_target_sizes[img_idx:img_idx+1])
                
                # 将所有张量移动到CPU进行可视化
                pred_boxes = processed_outputs['boxes'].detach().cpu()
                pred_scores = processed_outputs['scores'].detach().cpu()
                pred_labels = processed_outputs['labels'].detach().cpu()
                img_vis = img.detach().cpu()
                
                # 可视化检测结果
                vis_img = visualize_detection(
                    img_vis,
                    pred_boxes,
                    pred_scores,
                    pred_labels,
                    class_names=self.class_names,  # 如果有类别名称列表
                    threshold=0.5
                )
                
                # 保存结果
                save_path = vis_dir / f'pred_batch{batch_idx}_img{img_idx}.jpg'
                if dist_utils.is_main_process():
                    save_detection_result(vis_img, str(save_path))

        if self.output_dir:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth"
            )

        return




# #我额外加的，可视化目标检测结果
# def visualize_detection(image, pred_boxes, pred_scores, pred_labels, class_names=None, threshold=0.5):
#     """
#     可视化目标检测结果
#     Args:
#         image (torch.Tensor): 输入图像 [C,H,W]
#         pred_boxes (torch.Tensor): 预测框 [N,4]
#         pred_scores (torch.Tensor): 预测分数 [N]
#         pred_labels (torch.Tensor): 预测标签 [N]
#         class_names (list): 类别名称列表
#         threshold (float): 置信度阈值
#     Returns:
#         np.ndarray: 可视化后的图像
#     """
#     # 转换图像格式
#     if isinstance(image, torch.Tensor):
#         image = image.cpu().numpy().transpose(1, 2, 0)  # [C,H,W] -> [H,W,C]
#         image = (image * 255).astype(np.uint8)
#         image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
#     # 复制图像以免修改原图
#     image_vis = image.copy()
    
#     # 设置固定的绿色 (B,G,R)
#     color = (0, 255, 0)
    
#     # 遍历所有预测框
#     for box, score, label in zip(pred_boxes.cpu().numpy(), 
#                                pred_scores.cpu().numpy(), 
#                                pred_labels.cpu().numpy()):
#         if score < threshold:
#             continue
            
#         # 获取框的坐标
#         x1, y1, x2, y2 = box.astype(int)
        
#         # 获取类别名称
#         if class_names is not None:
#             label_name = class_names[int(label)]
#         else:
#             label_name = f'class_{label}'
            
#         # 画框（使用绿色）
#         cv2.rectangle(image_vis, (x1, y1), (x2, y2), color, 2)
        
#         # 添加标签和分数
#         text = f'{label_name}: {score:.2f}'
#         font_scale = 0.5
#         thickness = 1
#         (text_w, text_h), baseline = cv2.getTextSize(
#             text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
#         # 画文本背景框（使用绿色）
#         cv2.rectangle(image_vis, 
#                      (x1, y1 - text_h - baseline - 5),
#                      (x1 + text_w, y1),
#                      color, -1)
                     
#         # 画文本
#         cv2.putText(image_vis, text, (x1, y1 - 5),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 
#                     thickness)
    
#     return image_vis

# def save_detection_result(image_vis, save_path):
#     """
#     保存检测结果图像
#     Args:
#         image_vis (np.ndarray): 可视化后的图像
#         save_path (str): 保存路径
#     """
#     cv2.imwrite(save_path, image_vis)

    def val(self):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
            epoch=-1,
            use_wandb=False,
        )

        if self.output_dir:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth"
            )

        return
