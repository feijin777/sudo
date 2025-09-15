import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import binary_dilation
import math


class NonlinearProgressiveBufferLoss(nn.Module):
    """
    引入非线性函数的渐进式缓冲区损失函数
    关键改进：
    1. 非线性参数调度（sigmoid, cosine等）
    2. 非线性缓冲区权重函数
    3. 自适应温度调节
    4. 距离感知的缓冲区权重
    """
    def __init__(self, 
                 base_buffer_size=5,
                 min_buffer_size=2,
                 buffer_weight_start=0.1,
                 buffer_weight_end=0.5,
                 start_epoch=10,
                 total_epochs=400,
                 schedule_type='cosine',     # 'linear', 'cosine', 'sigmoid', 'exponential'
                 temperature_init=1.0,      # 初始温度参数
                 temperature_final=0.1,     # 最终温度参数
                 distance_aware=True):      # 是否使用距离感知权重
        super(NonlinearProgressiveBufferLoss, self).__init__()
        
        self.base_buffer_size = base_buffer_size
        self.min_buffer_size = min_buffer_size
        self.buffer_weight_start = buffer_weight_start
        self.buffer_weight_end = buffer_weight_end
        self.start_epoch = start_epoch
        self.total_epochs = total_epochs
        self.schedule_type = schedule_type
        self.temperature_init = temperature_init
        self.temperature_final = temperature_final
        self.distance_aware = distance_aware
        
        # 基础损失函数
        self.iou_loss = SoftIoULoss()
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        # 用于距离计算的卷积核
        self.register_buffer('distance_kernel', self._create_distance_kernel())
        
    def _create_distance_kernel(self, kernel_size=15):
        """创建距离权重卷积核"""
        center = kernel_size // 2
        kernel = torch.zeros(kernel_size, kernel_size)
        for i in range(kernel_size):
            for j in range(kernel_size):
                dist = math.sqrt((i - center) ** 2 + (j - center) ** 2)
                # 使用高斯分布作为距离权重
                kernel[i, j] = math.exp(-dist**2 / (2 * (center/3)**2))
        return kernel.unsqueeze(0).unsqueeze(0)
    
    def _nonlinear_schedule(self, epoch, schedule_type='cosine'):
        """
        非线性参数调度函数
        Returns: progress (0-1之间的进度值)
        """
        if epoch < self.start_epoch:
            return 0.0
        
        # 标准化到0-1
        t = min(1.0, (epoch - self.start_epoch) / (self.total_epochs - self.start_epoch))
        
        if schedule_type == 'linear':
            return t
        elif schedule_type == 'cosine':
            # 余弦退火：前期变化慢，后期变化快
            return (1 - math.cos(t * math.pi)) / 2
        elif schedule_type == 'sigmoid':
            # Sigmoid调度：平滑过渡
            # 将t映射到[-6, 6]，然后应用sigmoid
            sigmoid_input = (t - 0.5) * 12
            return torch.sigmoid(torch.tensor(sigmoid_input)).item()
        elif schedule_type == 'exponential':
            # 指数调度：前期变化慢，后期急剧变化
            return t ** 2
        elif schedule_type == 'inverse_exponential':
            # 反指数调度：前期变化快，后期变化慢
            return 1 - (1 - t) ** 2
        else:
            return t
    
    def _adaptive_temperature(self, epoch, pred, gt_mask):
        """
        自适应温度调节
        根据预测质量动态调整温度参数
        """
        progress = self._nonlinear_schedule(epoch, self.schedule_type)
        base_temp = self.temperature_init + (self.temperature_final - self.temperature_init) * progress
        
        # 根据预测质量调整温度
        with torch.no_grad():
            pred_sigmoid = torch.sigmoid(pred)
            # 计算预测的确信度（接近0或1的程度）
            confidence = torch.mean(torch.abs(pred_sigmoid - 0.5) * 2)  # 0-1之间
            # 确信度高时降低温度（更锐利），确信度低时提高温度（更平滑）
            adaptive_factor = 1.0 + 0.5 * (1.0 - confidence)
            
        return base_temp * adaptive_factor
    
    def _distance_aware_weights(self, gt_mask, buffer_zone):
        """
        基于距离的缓冲区权重计算
        离目标越近，权重越高
        """
        if not self.distance_aware:
            return buffer_zone
        
        B, C, H, W = gt_mask.shape
        device = gt_mask.device
        weighted_buffer = torch.zeros_like(buffer_zone)
        
        for b in range(B):
            for c in range(C):
                if gt_mask[b, c].sum() > 0:
                    # 使用卷积计算距离权重
                    target_mask = gt_mask[b:b+1, c:c+1]  # [1, 1, H, W]
                    
                    # 确保卷积核在正确设备上
                    if self.distance_kernel.device != device:
                        self.distance_kernel = self.distance_kernel.to(device)
                    
                    # 计算距离加权
                    padding = self.distance_kernel.shape[-1] // 2
                    distance_weights = F.conv2d(
                        target_mask.float(), 
                        self.distance_kernel, 
                        padding=padding
                    )
                    
                    # 归一化权重
                    distance_weights = F.interpolate(distance_weights, (H, W), mode='bilinear', align_corners=False)
                    distance_weights = torch.clamp(distance_weights, 0, 1)
                    
                    # 应用到缓冲区
                    weighted_buffer[b, c] = buffer_zone[b, c] * distance_weights[0, 0]
        
        return weighted_buffer
    
    def get_progressive_params(self, epoch, pred=None, gt_mask=None):
        """
        获取非线性调度的渐进式参数
        """
        progress = self._nonlinear_schedule(epoch, self.schedule_type)
        
        # 非线性缓冲区大小调度
        if self.schedule_type == 'cosine':
            # 余弦调度：前期保持大缓冲区，后期快速收缩
            buffer_progress = (1 + math.cos(progress * math.pi)) / 2
        elif self.schedule_type == 'sigmoid':
            # Sigmoid调度：平滑收缩
            sigmoid_input = (progress - 0.3) * 10  # 在30%进度后开始显著收缩
            buffer_progress = 1.0 - torch.sigmoid(torch.tensor(sigmoid_input)).item()
        else:
            buffer_progress = 1.0 - progress
        
        buffer_size = max(
            self.min_buffer_size,
            int(self.base_buffer_size * buffer_progress)
        )
        
        # 非线性权重调度
        weight_progress = self._nonlinear_schedule(epoch, 'sigmoid')  # 权重使用sigmoid调度
        buffer_weight = (
            self.buffer_weight_start + 
            (self.buffer_weight_end - self.buffer_weight_start) * weight_progress
        )
        
        # 自适应温度
        temperature = self._adaptive_temperature(epoch, pred, gt_mask) if pred is not None else 1.0
        
        return buffer_size, buffer_weight, temperature
    
    def create_buffer_zones(self, gt_mask, buffer_size):
        """
        创建缓冲区域（与之前相同，但增加了距离权重）
        """
        B, C, H, W = gt_mask.shape
        device = gt_mask.device
        
        target_core = gt_mask.clone()
        buffer_zone = torch.zeros_like(gt_mask)
        
        for b in range(B):
            for c in range(C):
                mask_np = gt_mask[b, c].cpu().numpy()
                
                if mask_np.max() > 0:
                    # 创建膨胀的目标区域作为缓冲区
                    dilated = binary_dilation(mask_np, iterations=buffer_size)
                    dilated_tensor = torch.from_numpy(dilated.astype(np.float32)).to(device)
                    
                    # 缓冲区 = 膨胀区域 - 原始目标区域
                    buffer_zone[b, c] = dilated_tensor - target_core[b, c]
        
        # 应用距离感知权重
        buffer_zone = self._distance_aware_weights(gt_mask, buffer_zone)
        
        # 背景区域 = 1 - 目标核心 - 缓冲区
        background = torch.clamp(1.0 - target_core - buffer_zone, 0, 1)
        
        return target_core, buffer_zone, background
    
    def _focal_weight(self, pred, alpha=2.0):
        """
        计算Focal权重，处理难易样本
        """
        pred_sigmoid = torch.sigmoid(pred)
        # 计算focal权重：预测越接近0.5（越困难），权重越高
        pt = torch.abs(pred_sigmoid - 0.5) * 2  # 0-1之间，越接近1越容易
        focal_weight = (1 - pt) ** alpha
        return focal_weight
    
    def _temperature_scaled_loss(self, pred, target, temperature):
        """
        温度调节的损失函数
        """
        # 应用温度缩放
        pred_scaled = pred / temperature
        return F.binary_cross_entropy_with_logits(pred_scaled, target, reduction='none')
    
    def forward(self, pred, gt_mask, epoch=0):
        """
        前向传播 - 使用非线性函数优化
        """
        # 获取非线性调度的参数
        buffer_size, buffer_weight, temperature = self.get_progressive_params(epoch, pred, gt_mask)
        
        # 创建区域掩码
        target_core, buffer_zone, background = self.create_buffer_zones(gt_mask, buffer_size)
        
        # 计算各区域的损失
        pred_sigmoid = torch.sigmoid(pred)
        
        # 1. 目标核心区域 - 带温度调节的严格约束
        core_loss = 0
        if target_core.sum() > 0:
            core_bce = self._temperature_scaled_loss(pred, gt_mask, temperature) * target_core
            # 应用focal权重处理难易样本
            focal_weight = self._focal_weight(pred * target_core)
            core_loss = (core_bce * focal_weight).sum() / (target_core.sum() + 1e-8)
        
        # 2. 缓冲区域 - 非线性宽松约束
        buffer_loss = 0
        if buffer_zone.sum() > 0:
            # 使用Huber损失替代MSE，对异常值更鲁棒
            buffer_target = torch.clamp(pred_sigmoid.detach(), 0.2, 0.8)
            
            # 非线性缓冲区目标：使用tanh函数平滑过渡
            buffer_smoothed = torch.tanh((pred_sigmoid - 0.5) * 2) * 0.3 + 0.5
            buffer_error = buffer_smoothed * buffer_zone - buffer_target * buffer_zone
            
            # Huber损失
            huber_delta = 0.1
            buffer_huber = torch.where(
                torch.abs(buffer_error) <= huber_delta,
                0.5 * buffer_error ** 2,
                huber_delta * (torch.abs(buffer_error) - 0.5 * huber_delta)
            )
            
            buffer_loss = buffer_huber.sum() / (buffer_zone.sum() + 1e-8) * buffer_weight
        
        # 3. 背景区域 - 带focal机制的标准约束
        bg_loss = 0
        if background.sum() > 0:
            bg_bce = self._temperature_scaled_loss(pred, torch.zeros_like(pred), temperature) * background
            bg_focal_weight = self._focal_weight(pred * background)
            bg_loss = (bg_bce * bg_focal_weight).sum() / (background.sum() + 1e-8)
        
        # 4. 全局IoU损失 - 保持整体一致性
        iou_loss = self.iou_loss(pred_sigmoid, gt_mask)
        
        # 5. 边界一致性损失（新增）
        boundary_loss = self._boundary_consistency_loss(pred_sigmoid, gt_mask, target_core, buffer_zone)
        
        # 非线性损失加权组合
        epoch_weight = self._nonlinear_schedule(epoch, 'sigmoid')
        total_loss = (
            core_loss + 
            buffer_loss + 
            bg_loss * (0.5 + 0.5 * epoch_weight) +  # 背景损失权重随训练增加
            0.3 * iou_loss + 
            0.1 * boundary_loss * epoch_weight  # 边界损失后期增强
        )
        
        return total_loss
    
    def _boundary_consistency_loss(self, pred, gt_mask, target_core, buffer_zone):
        """
        边界一致性损失：确保预测边界的平滑性
        """
        if buffer_zone.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        
        # 计算预测的梯度
        pred_grad_x = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
        pred_grad_y = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        
        # 在缓冲区内的梯度应该相对平滑
        buffer_grad_x = pred_grad_x * buffer_zone[:, :, :-1, :]
        buffer_grad_y = pred_grad_y * buffer_zone[:, :, :, :-1]
        
        boundary_loss = (buffer_grad_x.sum() + buffer_grad_y.sum()) / (buffer_zone.sum() + 1e-8)
        
        return boundary_loss


class SoftIoULoss(nn.Module):
    """增强版SoftIoULoss - 添加非线性平滑"""
    def __init__(self, smooth=1e-6, gamma=1.0):
        super(SoftIoULoss, self).__init__()
        self.smooth = smooth
        self.gamma = gamma  # 非线性因子
    
    def forward(self, preds, gt_masks):
        if isinstance(preds, list) or isinstance(preds, tuple):
            loss_total = 0
            for i, pred in enumerate(preds):
                loss = self._compute_iou_loss(pred, gt_masks)
                loss_total += loss * (0.8 ** i)  # 多尺度权重衰减
            return loss_total / len(preds)
        else:
            return self._compute_iou_loss(preds, gt_masks)
    
    def _compute_iou_loss(self, pred, gt_mask):
        intersection = pred * gt_mask
        union = pred + gt_mask - intersection
        
        # 非线性平滑IoU
        iou = (intersection.sum() + self.smooth) / (union.sum() + self.smooth)
        
        # 应用非线性变换
        if self.gamma != 1.0:
            iou = iou ** self.gamma
        
        return 1 - iou.mean()


# 使用示例和工厂函数
def create_progressive_loss(loss_type='nonlinear_progressive', **kwargs):
    """
    损失函数工厂
    """
    if loss_type == 'nonlinear_progressive':
        return NonlinearProgressiveBufferLoss(**kwargs)
    elif loss_type == 'progressive':
        # 降级到原始版本
        from progressive_buffer_loss import ProgressiveBufferLoss
        return ProgressiveBufferLoss(**kwargs)
    else:
        return SoftIoULoss()