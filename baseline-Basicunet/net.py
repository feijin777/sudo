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
from focalloss import FocalLoss
# 导入新的渐进式边界损失
from progressive_boundary_loss import ProgressiveBoundaryLoss, AdaptiveBoundaryLoss

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

class Net(nn.Module):
    def __init__(self, model_name, loss_type='progressive', loss_config=None):
        super(Net, self).__init__()
        self.model_name = model_name
        
        # 默认损失配置
        default_loss_config = {
            'base_loss': 'iou',
            'boundary_dilate_start': 7,
            'boundary_dilate_end': 1, 
            'warmup_epochs': 50,
            'total_epochs': 400,
            'boundary_weight_start': 0.1,
            'boundary_weight_end': 1.0,
            'target_weight': 2.0
        }
        
        if loss_config:
            default_loss_config.update(loss_config)
        
        # 选择损失函数类型
        if loss_type == 'progressive':
            self.cal_loss = ProgressiveBoundaryLoss(**default_loss_config)
            self.loss_needs_epoch = True
        elif loss_type == 'adaptive':
            adaptive_config = {
                'base_loss': default_loss_config['base_loss'],
                'min_dilate': 1,
                'max_dilate': 9,
                'adaptation_factor': 0.1
            }
            self.cal_loss = AdaptiveBoundaryLoss(**adaptive_config)
            self.loss_needs_epoch = True
        else:
            # 使用原始损失函数
            self.cal_loss = SoftIoULoss()
            self.loss_needs_epoch = False

        # 模型初始化（保持原有逻辑）
        if model_name == 'DNANet':
            self.model = DNANet()  
        elif model_name == 'DNANet_MSCN':
            self.model = DNANet_MSCN()
        elif model_name == 'DNANet_MultiBranch':
            self.model = DNANet_MultiBranch()
        elif model_name == 'DNANet_MSCN_stage1':
            self.model = DNANet_MSCN_stage1()
        elif model_name == 'HintDNANet':
            self.model = HintDNANet()
        elif model_name == 'HintBasicUNet':
            self.model = HintBasicUNet()
        elif model_name == 'ACM':
            self.model = ACM()
        elif model_name == 'ALCNet':
            self.model = ALCNet()
        elif model_name == 'ISNet':
            self.model = ISNet()
            if loss_type == 'original':
                self.cal_loss = ISNetLoss()
        elif model_name == 'RISTDnet':
            self.model = RISTDnet()
        elif model_name == 'UIUNet':
            self.model = UIUNet()
        elif model_name == 'UIUNet_MSCN':
            self.model = UIUNet_MSCN()
        elif model_name == 'U-Net':
            self.model = Unet()
        elif model_name == 'ISTDUNet':
            self.model = ISTDU_Net()
        elif model_name == 'ISTDUNet-CLIP':
            self.model = ISTDU_Net_CLIP()
        elif model_name == 'ISTDU_Net_MSCN':
            self.model = ISTDU_Net_MSCN()
        elif model_name == 'RDIAN':
            self.model = RDIAN()
        elif model_name == 'ResUNet':
            self.model = ResUNet()
        elif model_name == 'RISTDnet':
            self.model = RISTDnet()
        elif model_name == 'HomoFormer':
            self.model = HomoFormer()
        elif model_name == 'Uformer':
            self.model = Uformer()
        elif model_name == 'BasicUNet':
            self.model = BasicUNet()
        elif model_name == 'BasicUNet_plus_dropblock':
            self.model = BasicUNet_plus_dropblock()
        elif model_name == 'BasicUNet_plus_Spatialdrop':
            self.model = BasicUNet_plus_Spatialdrop()
        elif model_name == 'BasicUNet_woDeep':
            self.model = BasicUNet(deep_supervision=False)
        elif model_name == 'BasicUNet_simple':
            self.model = BasicUNet_Simple(deep_supervision=False)
        elif model_name == 'BasicUNet_plus':
            self.model = BasicUNet_plus()
        elif model_name == 'BasicUNet_plus_mscn':
            self.model = BasicUNet_plus_mscn()
        elif model_name == 'BasicUNet_plus_moe':
            self.model = BasicUNet_plus_moe()
        elif model_name == 'BasicUNet_plus_cons':
            self.model = BasicUNet_plus_cons()
            self.min_loss = SimMinLoss()
            self.max_loss = SimMaxLoss()            
        elif model_name =='BasicUNet_plus_cons_aug':
            self.model = BasicUNet_plus_cons_aug()
        elif model_name =='BasicUNet_plus_cons_cos':
            self.model = BasicUNet_plus_cons_cos()
        elif model_name == 'BasicUNet_plus_dysample':
            self.model = BasicUNet_plus_dysample()
        elif model_name == 'BasicUNet_plus2':
            self.model = BasicUNet_plus2()
        elif model_name == 'BasicUNet_pureRes':
            self.model = BasicUNet_pureRes()
        elif model_name == 'BasicUNet_fft':
            self.model = BasicUNet_fft()
        elif model_name =='BasicUNet_WOBOTH':
            self.model =BasicUNet_plus_woBOTH()
        elif model_name =='BasicUNet_WOCBAM':
            self.model =BasicUNet_plus_woCBAM()
        elif model_name =='BasicUNet_WOHFFM':
            self.model =BasicUNet_plus_woHFFM()
        elif model_name == 'HCFNet' :
            self.model = HCFNet()
            if loss_type == 'original':
                self.cal_loss = HCFNetLoss()
        elif model_name == 'MSHNet' :
            self.model = MSHNet(1)
        elif model_name == 'SCTransNet':
            self.model = SCTransNet()
            if loss_type == 'original':
                self.cal_loss = HierBCELoss()
            self.model.apply(weights_init_kaiming)
        elif model_name == 'VMUnet' :
            self.model = VMUNet()
        elif model_name =='MRF3Net':
            self.model = MRF3Net()
        elif model_name =='PBT':
            self.model = PBT()
        elif model_name =='RPCANet':
            self.model = RPCANet()
        elif model_name == 'VMUnet_CBAM' :
            self.model = VMUNet_CBAM()
        elif model_name == 'HintU':
            self.model = HintU()
            if loss_type == 'original':
                self.cal_loss = FocalLoss()
        elif model_name == 'SeRankDet':
            self.model = SeRankDet()
        elif model_name  == 'L2SK_UNet':
            self.model = L2SKNet_UNet()
        elif model_name == 'convnext':
            self.model = convnext()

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
            epoch: 当前训练轮数（用于渐进式损失）
        """
        if self.loss_needs_epoch and epoch is not None:
            loss = self.cal_loss(pred, gt_mask, epoch)
        else:
            loss = self.cal_loss(pred, gt_mask)
        return loss
    
    def get_loss_info(self):
        """获取当前损失函数的信息"""
        if hasattr(self.cal_loss, '__class__'):
            return self.cal_loss.__class__.__name__
        return "Unknown Loss"


# 扩展的网络创建函数
def create_net_with_progressive_loss(model_name, loss_config=None):
    """
    创建带有渐进式边界损失的网络
    
    Args:
        model_name: 模型名称
        loss_config: 损失函数配置字典，可包含：
            - loss_type: 'progressive', 'adaptive', 'original'
            - base_loss: 'iou', 'bce', 'focal'
            - boundary_dilate_start: 初始边界膨胀像素数
            - boundary_dilate_end: 最终边界膨胀像素数
            - warmup_epochs: 预热轮数
            - total_epochs: 总训练轮数
            - boundary_weight_start: 边界初始权重
            - boundary_weight_end: 边界最终权重
            - target_weight: 目标区域权重
    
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
        'target_weight': 2.0
    }
    
    if loss_config:
        default_config.update(loss_config)
    
    loss_type = default_config.pop('loss_type')
    
    return Net(model_name, loss_type=loss_type, loss_config=default_config)


# 使用示例
if __name__ == "__main__":
    # 方法1: 使用默认配置的渐进式边界损失
    net1 = Net('BasicUNet_plus', loss_type='progressive')
    
    # 方法2: 使用自定义配置
    custom_config = {
        'base_loss': 'iou',
        'boundary_dilate_start': 9,  # 更大的初始边界容忍度
        'boundary_dilate_end': 1,
        'warmup_epochs': 80,         # 更长的预热期
        'total_epochs': 500,
        'boundary_weight_start': 0.05, # 更小的初始边界权重
        'boundary_weight_end': 0.8,
        'target_weight': 3.0         # 更高的目标权重
    }
    net2 = Net('BasicUNet_plus', loss_type='progressive', loss_config=custom_config)
    
    # 方法3: 使用自适应边界损失
    net3 = Net('BasicUNet_plus', loss_type='adaptive')
    
    # 方法4: 使用便捷创建函数
    loss_config = {
        'loss_type': 'progressive',
        'boundary_dilate_start': 5,
        'warmup_epochs': 60
    }
    net4 = create_net_with_progressive_loss('BasicUNet_plus', loss_config)
    
    # 测试前向传播和损失计算
    batch_size = 2
    x = torch.randn(batch_size, 1, 256, 256)
    target = torch.randint(0, 2, (batch_size, 1, 256, 256)).float()
    
    with torch.no_grad():
        pred = net1(x)
        loss = net1.loss(pred, target, epoch=25)
        print(f"Progressive Loss at epoch 25: {loss.item():.4f}")
        
        # 比较不同epoch的损失行为
        early_loss = net1.loss(pred, target, epoch=5)
        late_loss = net1.loss(pred, target, epoch=350)
        
        print(f"Early training loss (epoch 5): {early_loss.item():.4f}")
        print(f"Late training loss (epoch 350): {late_loss.item():.4f}")
        print(f"Loss type: {net1.get_loss_info()}")