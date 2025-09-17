import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
import numpy as np
import cv2

class ProgressiveBoundaryLoss(nn.Module):
    def __init__(self, 
                 base_loss='iou',
                 boundary_dilate_start=7,
                 boundary_dilate_end=1,
                 warmup_epochs=50,
                 total_epochs=400,
                 boundary_weight_start=0.1,
                 boundary_weight_end=1.0,
                 target_weight=2.0,
                 kernel_type='square',  # 'square', 'circle', 'ellipse'
                 weight_schedule='linear',  # 'linear', 'cosine', 'exponential'
                 adaptive_weight=False, 
                 balance_factor=0.5):    # 平衡因子
        super(ProgressiveBoundaryLoss, self).__init__()
        
        self.base_loss = base_loss
        self.boundary_dilate_start = max(1, boundary_dilate_start)
        self.boundary_dilate_end = max(1, boundary_dilate_end)
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.boundary_weight_start = boundary_weight_start
        self.boundary_weight_end = boundary_weight_end
        self.target_weight = target_weight
        self.kernel_type = kernel_type
        self.weight_schedule = weight_schedule
        self.adaptive_weight = adaptive_weight
        self.balance_factor = balance_factor
        
        self.kernel_cache = {}
         
        if base_loss == 'bce':
            self.criterion = nn.BCEWithLogitsLoss(reduction='none')
        elif base_loss == 'focal':
            self.criterion = FocalLoss(reduction='none')
        else:  
            self.criterion = SoftIoULoss() 
            
    def create_kernel(self, dilate_size, kernel_type='square'):
        cache_key = (dilate_size, kernel_type)
        if cache_key in self.kernel_cache:
            return self.kernel_cache[cache_key]
            
        if kernel_type == 'square':
            kernel = np.ones((dilate_size*2+1, dilate_size*2+1), dtype=np.uint8)
        elif kernel_type == 'circle':
            # 创建圆形核
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size*2+1, dilate_size*2+1))
        elif kernel_type == 'ellipse':
            # 固定比例椭圆核
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size*2+1, int(dilate_size*1.5)+1))
        else: 
            kernel = np.ones((dilate_size*2+1, dilate_size*2+1), dtype=np.uint8)    
            
        self.kernel_cache[cache_key] = kernel
        return kernel
    
     #每个batch内单个处理       
    """ def get_boundary_mask(self, gt_mask, dilate_size):
        batch_size = gt_mask.shape[0]
        boundary_masks = []
        
        kernel = self.create_kernel(dilate_size, self.kernel_type)
        
        for i in range(batch_size):
            mask = gt_mask[i, 0].cpu().numpy().astype(np.uint8)
            
            # 使用OpenCV进行更高效的膨胀操作
            dilated_mask = cv2.dilate(mask, kernel, iterations=1)
            
            # 边界区域 = 膨胀区域 - 原始目标区域
            boundary_mask = dilated_mask.astype(np.float32) - mask.astype(np.float32)
            boundary_mask = np.clip(boundary_mask, 0, 1)
            boundary_masks.append(torch.from_numpy(boundary_mask))
            
        boundary_masks = torch.stack(boundary_masks).unsqueeze(1).to(gt_mask.device)
        return boundary_masks """
    
    #GPU加速和批量处理
    def get_boundary_mask(self, gt_mask, dilate_size):
        """
        Args:
            gt_mask: ground truth mask [B, 1, H, W]
            dilate_size: 膨胀尺寸
        Returns:
            boundary_mask: 边界区域掩码
        """
        mask = gt_mask.float()
        kernel_size = dilate_size * 2 + 1
        dilated_mask = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=dilate_size)
        boundary_mask = dilated_mask - mask
        boundary_mask = torch.clamp(boundary_mask, 0, 1)
        return boundary_mask
    
    def get_progressive_params(self, epoch):
        """
        获取当前epoch的渐进参数，支持多种调度策略
        """
        if epoch < self.warmup_epochs:
            progress = epoch / self.warmup_epochs
        else:
            remaining_epochs = max(1, self.total_epochs - self.warmup_epochs)
            progress = min(1.0, (epoch - self.warmup_epochs) / remaining_epochs)
        
        # 不同的权重调度策略
        if self.weight_schedule == 'cosine':
            # 余弦调度
            progress = 0.5 * (1 - np.cos(np.pi * progress))
        elif self.weight_schedule == 'exponential':
            # 指数调度
            progress = progress ** 2
        
        # 计算当前的膨胀尺寸(>=1)
        current_dilate = int(self.boundary_dilate_start * (1 - progress) + 
                           self.boundary_dilate_end * progress)
        current_dilate = max(1, current_dilate)
        
        # 计算当前的边界权重
        current_boundary_weight = (self.boundary_weight_start * (1 - progress) + 
                                 self.boundary_weight_end * progress)
        
        return current_dilate, current_boundary_weight, progress
    
    def compute_adaptive_weight(self, pred, target):
        """计算自适应权重，基于预测质量调整"""
        with torch.no_grad():
            pred_sigmoid = torch.sigmoid(pred)
            pred_binary = (pred_sigmoid > 0.5).float()
            
            # 计算IoU作为质量指标
            intersection = (pred_binary * target).sum()
            union = (pred_binary + target - pred_binary * target).sum()
            iou = (intersection + 1e-6) / (union + 1e-6)
            
            # 质量越低，边界容忍度应该越高
            quality_factor = 1.0 - iou.item()
            return quality_factor
    
    def forward(self, pred, target, epoch=0):
        # 获取渐进参数
        current_dilate, current_boundary_weight, progress = self.get_progressive_params(epoch)
        
        # 自适应权重调整
        if self.adaptive_weight:
            quality_factor = self.compute_adaptive_weight(pred, target)
            current_boundary_weight *= (1 + quality_factor)
        
        # 获取不同区域的掩码
        target_mask = (target > 0.5).float()
        boundary_mask = self.get_boundary_mask(target, current_dilate)
        
        # 确保boundary_mask不与target_mask重叠
        boundary_mask = boundary_mask * (1 - target_mask)
        background_mask = 1 - target_mask - boundary_mask
        background_mask = torch.clamp(background_mask, 0, 1)
        
        # 平衡权重
        balanced_target_weight = self.target_weight
        balanced_boundary_weight = current_boundary_weight * self.balance_factor
        balanced_background_weight = 1.0
        
        # 计算损失
        if self.base_loss == 'iou':
            total_loss = self._compute_weighted_iou_loss(
                pred, target, target_mask, boundary_mask, background_mask,
                balanced_target_weight, balanced_boundary_weight, balanced_background_weight
            )
        else:
            total_loss = self._compute_weighted_pixel_loss(
                pred, target, target_mask, boundary_mask, background_mask,
                balanced_target_weight, balanced_boundary_weight, balanced_background_weight
            )
        
        return total_loss
    
    def _compute_weighted_iou_loss(self, pred, target, target_mask, boundary_mask, background_mask,
                                   target_weight, boundary_weight, background_weight):
        """计算加权IoU损失"""
        pred_sigmoid = torch.sigmoid(pred)
        
        losses = []
        weights = []
        
        # 目标区域IoU
        if target_mask.sum() > 0:
            target_pred = pred_sigmoid * target_mask
            target_gt = target * target_mask
            target_iou = self._compute_region_iou(target_pred, target_gt)
            losses.append(1 - target_iou)
            weights.append(target_weight)
        
        # 边界区域IoU
        if boundary_mask.sum() > 0:
            boundary_pred = pred_sigmoid * boundary_mask
            boundary_gt = torch.ones_like(boundary_pred) * 0.5
            boundary_iou = self._compute_region_iou(boundary_pred, boundary_gt)
            losses.append(1 - boundary_iou)
            weights.append(boundary_weight)
        
        # 背景区域IoU
        if background_mask.sum() > 0:
            background_pred = pred_sigmoid * background_mask
            background_gt = torch.zeros_like(background_pred)
            background_iou = self._compute_region_iou(background_pred, background_gt)
            losses.append(1 - background_iou)
            weights.append(background_weight)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        # 加权平均
        losses = torch.stack(losses)
        weights = torch.tensor(weights, device=pred.device)
        weighted_loss = (losses * weights).sum() / weights.sum()
        
        return weighted_loss
    
    def _compute_region_iou(self, pred, target):
        intersection = (pred * target).sum()
        union = (pred + target - pred * target).sum()
        return (intersection + 1e-6) / (union + 1e-6)
    
    def _compute_weighted_pixel_loss(self, pred, target, target_mask, boundary_mask, background_mask,
                                     target_weight, boundary_weight, background_weight):
        weight_mask = (target_mask * target_weight + 
                      boundary_mask * boundary_weight + 
                      background_mask * background_weight)
        if self.base_loss == 'bce':
            pixel_loss = self.criterion(pred, target)
        else: 
            pred_sigmoid = torch.sigmoid(pred)
            pixel_loss = self.criterion(pred_sigmoid, target)
        weighted_loss = pixel_loss * weight_mask
        return weighted_loss.sum() / weight_mask.sum()


class AdaptiveBoundaryLoss(nn.Module):
    def __init__(self,
                 base_loss='iou',
                 min_dilate=1,
                 max_dilate=9,
                 adaptation_factor=0.1,
                 kernel_type='circle'):
        super(AdaptiveBoundaryLoss, self).__init__()
        
        self.base_loss = base_loss
        self.min_dilate = max(1, min_dilate)
        self.max_dilate = max_dilate
        self.adaptation_factor = adaptation_factor
        self.kernel_type = kernel_type
        self.kernel_cache = {}
        
        if base_loss == 'bce':
            self.criterion = nn.BCEWithLogitsLoss(reduction='none')
        elif base_loss == 'focal':
            self.criterion = FocalLoss(reduction='none')
        else:
            self.criterion = SoftIoULoss()
    
    def create_kernel(self, dilate_size, kernel_type='circle'):
        cache_key = (dilate_size, kernel_type)
        if cache_key in self.kernel_cache:
            return self.kernel_cache[cache_key]
            
        if kernel_type == 'square':
            kernel = np.ones((dilate_size*2+1, dilate_size*2+1), dtype=np.uint8)
        else:  
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size*2+1, dilate_size*2+1))
            
        self.kernel_cache[cache_key] = kernel
        return kernel
    
    def compute_prediction_quality(self, pred, target):
        """计算预测质量（IoU）"""
        with torch.no_grad():
            pred_sigmoid = torch.sigmoid(pred)
            pred_binary = (pred_sigmoid > 0.5).float()
            
            intersection = (pred_binary * target).sum()
            union = (pred_binary + target - pred_binary * target).sum()
            
            iou = (intersection + 1e-6) / (union + 1e-6)
            return iou.item()
    
    #GPU加速和批量处理
    def get_boundary_mask(self, gt_mask, dilate_size):
        """
        Args:
            gt_mask: ground truth mask [B, 1, H, W]
            dilate_size: 膨胀尺寸
        Returns:
            boundary_mask: 边界区域掩码
        """
        mask = gt_mask.float()
        kernel_size = dilate_size * 2 + 1
        dilated_mask = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=dilate_size)
        boundary_mask = dilated_mask - mask
        boundary_mask = torch.clamp(boundary_mask, 0, 1)
        return boundary_mask
    
    def forward(self, pred, target, epoch=0):
        """
        根据预测质量自适应调整边界容忍度
        """
        # 计算当前预测质量
        quality = self.compute_prediction_quality(pred, target)
        
        # 根据质量调整膨胀尺寸：质量越高，容忍度越低
        adaptive_dilate = int(self.max_dilate * (1 - quality) + self.min_dilate * quality)
        adaptive_dilate = max(self.min_dilate, min(self.max_dilate, adaptive_dilate))
        
        # 获取区域掩码
        target_mask = (target > 0.5).float()
        boundary_mask = self.get_boundary_mask(target, adaptive_dilate)
        boundary_mask = boundary_mask * (1 - target_mask)  # 避免重叠
        background_mask = 1 - target_mask - boundary_mask
        background_mask = torch.clamp(background_mask, 0, None)
        
        # 权重：预测质量越高，边界权重越高
        boundary_weight = 0.1 + 0.9 * quality
        
        # 计算损失
        if self.base_loss == 'iou':
            pred_sigmoid = torch.sigmoid(pred)
            
            # 分别计算不同区域的IoU损失
            target_iou = self._compute_region_iou(pred_sigmoid * target_mask, target * target_mask)
            boundary_iou = self._compute_region_iou(pred_sigmoid * boundary_mask, 
                                                   torch.ones_like(boundary_mask) * 0.5 * boundary_mask)
            background_iou = self._compute_region_iou(pred_sigmoid * background_mask, 
                                                     torch.zeros_like(background_mask))
            
            loss = (2.0 * (1 - target_iou) + 
                   boundary_weight * (1 - boundary_iou) + 
                   1.0 * (1 - background_iou)) / (2.0 + boundary_weight + 1.0)
        else:
            weight_mask = target_mask * 2.0 + boundary_mask * boundary_weight + background_mask * 1.0
            if self.base_loss == 'bce':
                pixel_loss = self.criterion(pred, target)
            else:
                pred_sigmoid = torch.sigmoid(pred)
                pixel_loss = self.criterion(pred_sigmoid, target)
            loss = (pixel_loss * weight_mask).sum() / weight_mask.sum()
        
        return loss
    
    def _compute_region_iou(self, pred, target):
        """计算区域IoU"""
        intersection = (pred * target).sum()
        union = (pred + target - pred * target).sum()
        return (intersection + 1e-6) / (union + 1e-6)


class FocalLoss(nn.Module):
    def __init__(self, alpha=2.0, gamma=4.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        eps = 1e-12
        pred = torch.clamp(pred, eps, 1 - eps)
        pos_weights = target
        neg_weights = (1 - target).pow(self.gamma) 
        pos_loss = -(pred + eps).log() * (1 - pred).pow(self.alpha) * pos_weights
        neg_loss = -(1 - pred + eps).log() * pred.pow(self.alpha) * neg_weights
        loss = pos_loss + neg_loss  
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class SoftIoULoss(nn.Module):
    def __init__(self):
        super(SoftIoULoss, self).__init__()

    def forward(self, pred, target):
        if isinstance(pred, (list, tuple)):
            loss_total = 0
            for i in range(len(pred)):
                current_pred = torch.sigmoid(pred[i])
                smooth = 1e-6
                intersection = current_pred * target
                loss = (intersection.sum() + smooth) / (
                    current_pred.sum() + target.sum() - intersection.sum() + smooth)
                loss = 1 - loss
                loss_total = loss_total + loss
            return loss_total / len(pred) 
        else:
            pred = torch.sigmoid(pred)
            smooth = 1e-6
            intersection = pred * target
            loss = (intersection.sum() + smooth) / (
                pred.sum() + target.sum() - intersection.sum() + smooth)
            loss = 1 - loss
            return loss