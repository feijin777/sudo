from math import sqrt
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from model import BasicUNet
from model.BasicUNet.model_BasicUNet import *
from utils import *
import os
from loss import *
from model import *
from loss import NonlinearProgressiveBufferLoss, create_progressive_loss

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

class Net(nn.Module):
    def __init__(self, model_name, loss_type='nonlinear_progressive', **loss_kwargs):
        super(Net, self).__init__()
        self.model_name = model_name
        self.loss_type = loss_type
        
        # 选择损失函数
        if loss_type == 'nonlinear_progressive':
            # 非线性渐进式缓冲区损失
            self.cal_loss = NonlinearProgressiveBufferLoss(**loss_kwargs)
        else:
            # 使用工厂函数创建其他类型的损失
            self.cal_loss = create_progressive_loss(loss_type, **loss_kwargs)

        if model_name == 'DNANet':
            self.model = DNANet()  
        elif model_name == 'BasicUNet_plus':
            self.model = BasicUNet_plus()

    def weights_init_kaiming(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        elif classname.find('Linear') != -1:
            init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        elif classname.find('BatchNorm') != -1:
            init.normal_(m.weight.data, 1.0, 0.02)
            init.constant_(m.bias.data, 0.0)

    def forward(self, img, f=None, epoch=None):
        if f is not None:
            return self.model(img, f)
        elif epoch is not None:
            return self.model(img, epoch)
        else:
            return self.model(img)

    def loss(self, pred, gt_mask, epoch=0):
        """
        计算损失 - 支持非线性损失函数
        """
        if hasattr(self.cal_loss, 'forward'):
            # 对于自定义损失函数，传入epoch
            if 'epoch' in self.cal_loss.forward.__code__.co_varnames:
                loss = self.cal_loss(pred, gt_mask, epoch)
            else:
                loss = self.cal_loss(pred, gt_mask)
        else:
            # 兼容原有损失函数
            loss = self.cal_loss(pred, gt_mask)
        
        return loss
    
    def get_loss_info(self):
        """
        获取损失函数的当前状态信息（增强版）
        """
        info = {
            'loss_type': self.loss_type,
            'model_name': self.model_name
        }
        
        if hasattr(self.cal_loss, 'schedule_type'):
            info['schedule_type'] = self.cal_loss.schedule_type
            info['distance_aware'] = self.cal_loss.distance_aware
            info['temperature_range'] = f"{self.cal_loss.temperature_final:.2f}-{self.cal_loss.temperature_init:.2f}"
            
        if hasattr(self.cal_loss, 'get_progressive_params'):
            try:
                # 获取当前参数（需要dummy输入）
                dummy_pred = torch.randn(1, 1, 32, 32)
                dummy_gt = torch.zeros(1, 1, 32, 32)
                if hasattr(self.cal_loss, '_current_epoch'):
                    buffer_size, buffer_weight, temperature = self.cal_loss.get_progressive_params(
                        self.cal_loss._current_epoch, dummy_pred, dummy_gt
                    )
                    info['current_buffer_size'] = buffer_size
                    info['current_buffer_weight'] = f"{buffer_weight:.3f}"
                    info['current_temperature'] = f"{temperature:.3f}"
            except:
                pass
                
        return info
    
    def set_epoch(self, epoch):
        """设置当前epoch（用于损失函数调度）"""
        if hasattr(self.cal_loss, '_current_epoch'):
            self.cal_loss._current_epoch = epoch
        else:
            # 动态添加属性
            setattr(self.cal_loss, '_current_epoch', epoch)
    
    def visualize_loss_components(self, pred, gt_mask, epoch=0, save_path=None):
        """
        可视化损失函数的各个组件（调试用）
        """
        if not hasattr(self.cal_loss, 'create_buffer_zones'):
            return None
        
        with torch.no_grad():
            # 获取当前参数
            buffer_size, buffer_weight, temperature = self.cal_loss.get_progressive_params(epoch, pred, gt_mask)
            
            # 创建区域掩码
            target_core, buffer_zone, background = self.cal_loss.create_buffer_zones(gt_mask, buffer_size)
            
            if save_path:
                import matplotlib.pyplot as plt
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                
                # 原始输入
                axes[0,0].imshow(gt_mask[0,0].cpu(), cmap='gray')
                axes[0,0].set_title('Ground Truth')
                axes[0,0].axis('off')
                
                axes[0,1].imshow(torch.sigmoid(pred[0,0]).cpu(), cmap='gray')
                axes[0,1].set_title('Prediction')
                axes[0,1].axis('off')
                
                # 区域分解
                axes[0,2].imshow(target_core[0,0].cpu(), cmap='Reds')
                axes[0,2].set_title('Target Core')
                axes[0,2].axis('off')
                
                axes[1,0].imshow(buffer_zone[0,0].cpu(), cmap='Blues')
                axes[1,0].set_title(f'Buffer Zone (size={buffer_size})')
                axes[1,0].axis('off')
                
                axes[1,1].imshow(background[0,0].cpu(), cmap='Greens')
                axes[1,1].set_title('Background')
                axes[1,1].axis('off')
                
                # 组合视图
                combined = target_core[0,0].cpu() * 2 + buffer_zone[0,0].cpu()
                axes[1,2].imshow(combined, cmap='viridis')
                axes[1,2].set_title('Combined Regions')
                axes[1,2].axis('off')
                
                plt.suptitle(f'Loss Components at Epoch {epoch}\n'
                           f'Buffer Weight: {buffer_weight:.3f}, Temperature: {temperature:.3f}')
                plt.tight_layout()
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
            return {
                'buffer_size': buffer_size,
                'buffer_weight': buffer_weight,
                'temperature': temperature,
                'target_core_ratio': float(target_core.sum() / gt_mask.numel()),
                'buffer_zone_ratio': float(buffer_zone.sum() / gt_mask.numel())
            }


class HybridLoss(nn.Module):
    """
    混合损失函数 - 结合多种非线性损失
    """
    def __init__(self, 
                 primary_loss='nonlinear_progressive',
                 auxiliary_losses=['focal', 'dice'],
                 loss_weights=[0.7, 0.2, 0.1],
                 **kwargs):
        super(HybridLoss, self).__init__()
        
        self.primary_loss = create_progressive_loss(primary_loss, **kwargs)
        self.auxiliary_losses = nn.ModuleList()
        self.loss_weights = loss_weights
        
        # 创建辅助损失
        for aux_loss in auxiliary_losses:
            if aux_loss == 'focal':
                self.auxiliary_losses.append(self._create_focal_loss())
            elif aux_loss == 'dice':
                self.auxiliary_losses.append(self._create_dice_loss())
            elif aux_loss == 'boundary':
                self.auxiliary_losses.append(self._create_boundary_loss())
    
    def _create_focal_loss(self):
        """创建Focal损失"""
        class FocalLoss(nn.Module):
            def __init__(self, alpha=0.8, gamma=2.0):
                super().__init__()
                self.alpha = alpha
                self.gamma = gamma
                
            def forward(self, pred, target):
                pred_sigmoid = torch.sigmoid(pred)
                ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
                
                p_t = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
                focal_weight = (1 - p_t) ** self.gamma
                
                if self.alpha is not None:
                    alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
                    focal_weight = alpha_t * focal_weight
                    
                return (focal_weight * ce_loss).mean()
        
        return FocalLoss()
    
    def _create_dice_loss(self):
        """创建Dice损失"""
        class DiceLoss(nn.Module):
            def __init__(self, smooth=1e-6):
                super().__init__()
                self.smooth = smooth
                
            def forward(self, pred, target):
                pred_sigmoid = torch.sigmoid(pred)
                intersection = (pred_sigmoid * target).sum()
                dice = (2 * intersection + self.smooth) / (pred_sigmoid.sum() + target.sum() + self.smooth)
                return 1 - dice
        
        return DiceLoss()
    
    def _create_boundary_loss(self):
        """创建边界损失"""
        class BoundaryLoss(nn.Module):
            def forward(self, pred, target):
                # 计算边界
                def get_boundary(mask):
                    mask_eroded = F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
                    boundary = mask + mask_eroded
                    return torch.clamp(boundary, 0, 1)
                
                pred_sigmoid = torch.sigmoid(pred)
                pred_boundary = get_boundary(pred_sigmoid)
                target_boundary = get_boundary(target)
                
                return F.binary_cross_entropy(pred_boundary, target_boundary)
        
        return BoundaryLoss()
    
    def forward(self, pred, target, epoch=0):
        """前向传播 - 组合多个损失"""
        # 主损失
        if hasattr(self.primary_loss, 'forward') and 'epoch' in self.primary_loss.forward.__code__.co_varnames:
            primary = self.primary_loss(pred, target, epoch)
        else:
            primary = self.primary_loss(pred, target)
        
        total_loss = self.loss_weights[0] * primary
        
        # 辅助损失
        for i, aux_loss in enumerate(self.auxiliary_losses):
            aux_value = aux_loss(pred, target)
            total_loss += self.loss_weights[i + 1] * aux_value
        
        return total_loss