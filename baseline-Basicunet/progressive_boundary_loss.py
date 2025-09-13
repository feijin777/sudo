import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
import numpy as np

class ProgressiveBoundaryLoss(nn.Module):
    """
    渐进式边界损失函数
    在训练前期对目标边界区域给予更多容忍度，随着训练进行逐渐收紧约束
    """
    def __init__(self, 
                 base_loss='iou',  # 基础损失: 'iou', 'bce', 'focal'
                 boundary_dilate_start=7,  # 初始边界膨胀像素数
                 boundary_dilate_end=1,    # 最终边界膨胀像素数
                 warmup_epochs=50,         # 预热轮数
                 total_epochs=400,         # 总训练轮数
                 boundary_weight_start=0.1, # 边界初始权重
                 boundary_weight_end=1.0,   # 边界最终权重
                 target_weight=2.0):        # 目标区域权重
        super(ProgressiveBoundaryLoss, self).__init__()
        
        self.base_loss = base_loss
        self.boundary_dilate_start = boundary_dilate_start
        self.boundary_dilate_end = boundary_dilate_end
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.boundary_weight_start = boundary_weight_start
        self.boundary_weight_end = boundary_weight_end
        self.target_weight = target_weight
        
        # 基础损失函数
        if base_loss == 'bce':
            self.criterion = nn.BCELoss(reduction='none')
        elif base_loss == 'focal':
            self.criterion = FocalLoss(reduction='none')
        else:  # iou
            self.criterion = SoftIoULoss()
            
    def get_boundary_mask(self, gt_mask, dilate_size):
        """
        获取边界掩码
        Args:
            gt_mask: ground truth mask [B, 1, H, W]
            dilate_size: 膨胀尺寸
        Returns:
            boundary_mask: 边界区域掩码
        """
        batch_size = gt_mask.shape[0]
        boundary_masks = []
        
        for i in range(batch_size):
            mask = gt_mask[i, 0].cpu().numpy()  # [H, W]
            
            # 创建膨胀核
            kernel = np.ones((dilate_size*2+1, dilate_size*2+1))
            
            # 膨胀操作
            dilated_mask = ndimage.binary_dilation(mask > 0.5, structure=kernel)
            
            # 边界区域 = 膨胀区域 - 原始目标区域
            boundary_mask = dilated_mask.astype(np.float32) - (mask > 0.5).astype(np.float32)
            boundary_masks.append(torch.from_numpy(boundary_mask))
            
        boundary_masks = torch.stack(boundary_masks).unsqueeze(1).to(gt_mask.device)
        return boundary_masks
    
    def get_progressive_params(self, epoch):
        """
        获取当前epoch的渐进参数
        """
        if epoch < self.warmup_epochs:
            # 预热阶段：线性递增
            progress = epoch / self.warmup_epochs
        else:
            # 正常训练阶段：继续线性递增，但速度较慢
            remaining_epochs = self.total_epochs - self.warmup_epochs
            progress = min(1.0, (epoch - self.warmup_epochs) / remaining_epochs)
        
        # 计算当前的膨胀尺寸（线性递减）
        current_dilate = int(self.boundary_dilate_start * (1 - progress) + 
                           self.boundary_dilate_end * progress)
        current_dilate = max(1, current_dilate)
        
        # 计算当前的边界权重（线性递增）
        current_boundary_weight = (self.boundary_weight_start * (1 - progress) + 
                                 self.boundary_weight_end * progress)
        
        return current_dilate, current_boundary_weight
    
    def forward(self, pred, target, epoch=0):
        """
        前向传播
        Args:
            pred: 预测结果 [B, 1, H, W]
            target: 真实标签 [B, 1, H, W]
            epoch: 当前训练轮数
        """
        # 获取渐进参数
        current_dilate, current_boundary_weight = self.get_progressive_params(epoch)
        
        # 获取不同区域的掩码
        target_mask = (target > 0.5).float()  # 目标区域
        boundary_mask = self.get_boundary_mask(target, current_dilate)  # 边界缓冲区域
        background_mask = 1 - target_mask - boundary_mask  # 背景区域
        background_mask = torch.clamp(background_mask, 0, 1)  # 确保非负
        
        # 创建权重掩码
        weight_mask = (target_mask * self.target_weight + 
                      boundary_mask * current_boundary_weight + 
                      background_mask * 1.0)
        
        # 计算基础损失
        if self.base_loss == 'iou':
            # 对不同区域分别计算IoU损失
            target_loss = self.compute_weighted_iou_loss(pred, target_mask, target_mask)
            boundary_loss = self.compute_weighted_iou_loss(pred, target, boundary_mask)
            background_loss = self.compute_weighted_iou_loss(pred, torch.zeros_like(target), background_mask)
            
            total_loss = (target_loss * self.target_weight + 
                         boundary_loss * current_boundary_weight + 
                         background_loss * 1.0) / (self.target_weight + current_boundary_weight + 1.0)
        else:
            # BCE或Focal Loss
            pred_sigmoid = torch.sigmoid(pred) if self.base_loss != 'bce_logits' else pred
            pixel_loss = self.criterion(pred_sigmoid, target)
            
            # 应用权重
            weighted_loss = pixel_loss * weight_mask
            total_loss = weighted_loss.mean()
        
        return total_loss
    
    def compute_weighted_iou_loss(self, pred, target, weight_mask):
        """计算加权IoU损失"""
        pred_sigmoid = torch.sigmoid(pred)
        
        # 只在有权重的区域计算IoU
        if weight_mask.sum() < 1e-6:
            return torch.tensor(0.0, device=pred.device)
            
        masked_pred = pred_sigmoid * weight_mask
        masked_target = target * weight_mask
        
        intersection = (masked_pred * masked_target).sum()
        union = (masked_pred + masked_target - masked_pred * masked_target).sum()
        
        iou = (intersection + 1e-6) / (union + 1e-6)
        return 1 - iou


class AdaptiveBoundaryLoss(nn.Module):
    """
    自适应边界损失函数
    根据预测质量动态调整边界容忍度
    """
    def __init__(self,
                 base_loss='iou',
                 min_dilate=1,
                 max_dilate=9,
                 adaptation_factor=0.1):
        super(AdaptiveBoundaryLoss, self).__init__()
        
        self.base_loss = base_loss
        self.min_dilate = min_dilate
        self.max_dilate = max_dilate
        self.adaptation_factor = adaptation_factor
        
        if base_loss == 'bce':
            self.criterion = nn.BCELoss(reduction='none')
        elif base_loss == 'focal':
            self.criterion = FocalLoss(reduction='none')
        else:
            self.criterion = SoftIoULoss()
    
    def compute_prediction_quality(self, pred, target):
        """计算预测质量（IoU）"""
        pred_sigmoid = torch.sigmoid(pred)
        pred_binary = (pred_sigmoid > 0.5).float()
        
        intersection = (pred_binary * target).sum()
        union = (pred_binary + target - pred_binary * target).sum()
        
        iou = (intersection + 1e-6) / (union + 1e-6)
        return iou.item()
    
    def forward(self, pred, target, epoch=0):
        """
        根据预测质量自适应调整边界容忍度
        """
        # 计算当前预测质量
        quality = self.compute_prediction_quality(pred, target)
        
        # 根据质量调整膨胀尺寸：质量越高，容忍度越低
        adaptive_dilate = int(self.max_dilate * (1 - quality) + self.min_dilate * quality)
        adaptive_dilate = max(self.min_dilate, min(self.max_dilate, adaptive_dilate))
        
        # 获取边界掩码
        target_mask = (target > 0.5).float()
        boundary_mask = self.get_boundary_mask(target, adaptive_dilate)
        
        # 计算权重：预测质量越高，边界权重越高
        boundary_weight = 0.1 + 0.9 * quality
        
        # 创建权重掩码
        weight_mask = target_mask * 2.0 + boundary_mask * boundary_weight + (1 - target_mask - boundary_mask) * 1.0
        weight_mask = torch.clamp(weight_mask, 0, None)
        
        # 计算损失
        if self.base_loss == 'iou':
            pred_sigmoid = torch.sigmoid(pred)
            weighted_pred = pred_sigmoid * weight_mask
            weighted_target = target * weight_mask
            
            intersection = (weighted_pred * weighted_target).sum()
            union = (weighted_pred + weighted_target - weighted_pred * weighted_target).sum()
            
            loss = 1 - (intersection + 1e-6) / (union + 1e-6)
        else:
            pred_sigmoid = torch.sigmoid(pred)
            pixel_loss = self.criterion(pred_sigmoid, target)
            loss = (pixel_loss * weight_mask).mean()
        
        return loss
    
    def get_boundary_mask(self, gt_mask, dilate_size):
        """获取边界掩码（复用ProgressiveBoundaryLoss的方法）"""
        batch_size = gt_mask.shape[0]
        boundary_masks = []
        
        for i in range(batch_size):
            mask = gt_mask[i, 0].cpu().numpy()
            kernel = np.ones((dilate_size*2+1, dilate_size*2+1))
            dilated_mask = ndimage.binary_dilation(mask > 0.5, structure=kernel)
            boundary_mask = dilated_mask.astype(np.float32) - (mask > 0.5).astype(np.float32)
            boundary_masks.append(torch.from_numpy(boundary_mask))
            
        boundary_masks = torch.stack(boundary_masks).unsqueeze(1).to(gt_mask.device)
        return boundary_masks


# 为了兼容现有代码，需要定义FocalLoss和SoftIoULoss
class FocalLoss(nn.Module):
    def __init__(self, alpha=2.0, gamma=4.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        eps = 1e-12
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
        if isinstance(pred, list) or isinstance(pred, tuple):
            loss_total = 0
            for i in range(len(pred)):
                current_pred = pred[i]
                smooth = 1
                intersection = current_pred * target
                loss = (intersection.sum() + smooth) / (current_pred.sum() + target.sum() - intersection.sum() + smooth)
                loss = 1 - loss.mean()
                loss_total = loss_total + loss
            return loss_total / len(pred)
        else:
            smooth = 1
            intersection = pred * target
            loss = (intersection.sum() + smooth) / (pred.sum() + target.sum() - intersection.sum() + smooth)
            loss = 1 - loss.mean()
            return loss


# 使用示例
if __name__ == "__main__":
    # 创建渐进式边界损失
    progressive_loss = ProgressiveBoundaryLoss(
        base_loss='iou',
        boundary_dilate_start=7,
        boundary_dilate_end=1,
        warmup_epochs=50,
        total_epochs=400,
        boundary_weight_start=0.1,
        boundary_weight_end=1.0,
        target_weight=2.0
    )
    
    # 创建自适应边界损失
    adaptive_loss = AdaptiveBoundaryLoss(
        base_loss='iou',
        min_dilate=1,
        max_dilate=9
    )
    
    # 模拟数据
    batch_size, channels, height, width = 4, 1, 256, 256
    pred = torch.randn(batch_size, channels, height, width)
    target = torch.randint(0, 2, (batch_size, channels, height, width)).float()
    
    # 计算损失
    epoch = 25
    prog_loss = progressive_loss(pred, target, epoch)
    adapt_loss = adaptive_loss(pred, target, epoch)
    
    print(f"Progressive Loss: {prog_loss.item():.4f}")
    print(f"Adaptive Loss: {adapt_loss.item():.4f}")