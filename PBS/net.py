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
from focalloss import FocalLoss as OriginalFocalLoss
from progressive_boundary_loss import ProgressiveBoundaryLoss, AdaptiveBoundaryLoss

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

class Net(nn.Module):
    def __init__(self, model_name, loss_type='progressive', loss_config=None):
        super(Net, self).__init__()
        self.model_name = model_name
        
        default_loss_config = {
            'base_loss': 'iou',
            'boundary_dilate_start': 7,
            'boundary_dilate_end': 1, 
            'warmup_epochs': 50,
            'total_epochs': 400,
            'boundary_weight_start': 0.1,
            'boundary_weight_end': 1.0,
            'target_weight': 2.0,
            'kernel_type': 'square',
            'weight_schedule': 'linear',
            'adaptive_weight': False,
            'balance_factor': 0.5
        }
        
        if loss_config:
            default_loss_config.update(loss_config)
        if loss_type == 'progressive':
            self.cal_loss = ProgressiveBoundaryLoss(**default_loss_config)
            self.loss_needs_epoch = True
        elif loss_type == 'adaptive':
            adaptive_config = {
                'base_loss': default_loss_config['base_loss'],
                'min_dilate': 1,
                'max_dilate': 9,
                'adaptation_factor': 0.1,
                'kernel_type': default_loss_config.get('kernel_type', 'circle')
            }
            self.cal_loss = AdaptiveBoundaryLoss(**adaptive_config)
            self.loss_needs_epoch = True
        else:
            self.cal_loss = SoftIoULoss()
            self.loss_needs_epoch = False

        if model_name == 'BasicUNet':
            self.model = BasicUNet()
        elif model_name == 'BasicUNet_plus':
            self.model = BasicUNet_plus()
        elif model_name == 'BasicUNet_plus_cons':
            self.model = BasicUNet_plus_cons()
            self.min_loss = SimMinLoss()
            self.max_loss = SimMaxLoss()
        elif model_name == 'ISNet':
            self.model = ISNet()
            if loss_type == 'original':
                self.cal_loss = ISNetLoss()
        elif model_name == 'HCFNet':
            self.model = HCFNet()
            if loss_type == 'original':
                self.cal_loss = HCFNetLoss()
        elif model_name == 'SCTransNet':
            self.model = SCTransNet()
            if loss_type == 'original':
                self.cal_loss = HierBCELoss()
            self.model.apply(weights_init_kaiming)
        elif model_name == 'HintU':
            self.model = HintU()
            if loss_type == 'original':
                self.cal_loss = OriginalFocalLoss()
        else:
            try:
                model_class = globals().get(model_name)
                if model_class:
                    self.model = model_class()
                else:
                    raise ValueError(f"Unsupported model: {model_name}")
            except:
                raise ValueError(f"Failed to initialize model: {model_name}")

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

    def loss(self, pred, gt_mask, epoch=None):
        """
        计算损失函数
        Args:
            pred: 预测结果
            gt_mask: 真实标签
            epoch: 当前训练轮数
        """
        try:
            if self.loss_needs_epoch and epoch is not None:
                loss = self.cal_loss(pred, gt_mask, epoch)
            else:
                loss = self.cal_loss(pred, gt_mask)
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Invalid loss detected at epoch {epoch}")
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
                
            return loss
        except Exception as e:
            print(f"Error in loss computation: {e}")
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
    
    def get_loss_info(self):
        if hasattr(self.cal_loss, '__class__'):
            return self.cal_loss.__class__.__name__
        return "Unknown Loss"
    
    def get_current_loss_params(self, epoch=None):
        if hasattr(self.cal_loss, 'get_progressive_params') and epoch is not None:
            try:
                return self.cal_loss.get_progressive_params(epoch)
            except:
                return None, None, None
        return None, None, None


def create_net_with_progressive_loss(model_name, loss_config=None):
    """
    创建带有渐进式边界损失的网络
    
    Args:
        model_name: 模型名称
        loss_config: 损失函数配置字典
    
    Returns:
        Net实例
    """
    default_config = {
        'loss_type': 'progressive',
        'base_loss': 'iou',
        'boundary_dilate_start': 7,
        'boundary_dilate_end': 1,
        'warmup_epochs': 50,
        'total_epochs': 400,
        'boundary_weight_start': 0.1,
        'boundary_weight_end': 1.0,
        'target_weight': 2.0,
        #'kernel_type': 'square',
        'kernel_type': 'ellipse',
        #'weight_schedule': 'linear',
        'weight_schedule': 'cosine',
        'adaptive_weight': False,
        'balance_factor': 0.5
    }
    
    if loss_config:
        default_config.update(loss_config)
    
    loss_type = default_config.pop('loss_type')
    
    return Net(model_name, loss_type=loss_type, loss_config=default_config)


class RiskMitigatedProgressiveLoss(ProgressiveBoundaryLoss):
    def __init__(self, **kwargs):
        # 添加风险缓解参数
        self.max_boundary_ratio = kwargs.pop('max_boundary_ratio', 0.3)  # 边界区域最大占比
        self.correction_factor = kwargs.pop('correction_factor', 0.1)    # 后期纠正因子
        super().__init__(**kwargs)
    
    def forward(self, pred, target, epoch=0):
        # 计算原始损失
        base_loss = super().forward(pred, target, epoch)
        
        # 限制边界区域影响
        current_dilate, current_boundary_weight, progress = self.get_progressive_params(epoch)
        
        # 后期增加纠正机制
        if progress > 0.8: 
            target_mask = (target > 0.5).float()
            pred_sigmoid = torch.sigmoid(pred)
            
            # 计算边界偏移程度
            boundary_error = torch.abs(pred_sigmoid - target) * target_mask
            correction_loss = boundary_error.mean() * self.correction_factor
            
            base_loss = base_loss + correction_loss
        
        return base_loss


""" if __name__ == "__main__":
    # 测试代码
    print("Testing improved progressive boundary loss...")
    
    # 创建网络
    net = create_net_with_progressive_loss('BasicUNet_plus', {
        'loss_type': 'progressive',
        'kernel_type': 'circle',
        'weight_schedule': 'cosine',
        'adaptive_weight': True
    })
    
    # 测试前向传播
    batch_size = 2
    x = torch.randn(batch_size, 1, 256, 256)
    target = torch.randint(0, 2, (batch_size, 1, 256, 256)).float()
    
    with torch.no_grad():
        pred = net(x)
        
        # 测试不同epoch的损失
        for epoch in [0, 25, 100, 200, 350]:
            loss = net.loss(pred, target, epoch)
            dilate, weight, progress = net.get_current_loss_params(epoch)
            print(f"Epoch {epoch:3d}: Loss={loss.item():.4f}, Dilate={dilate}, Weight={weight:.3f}, Progress={progress:.3f}")
    
    print("Test completed successfully!") """