import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
from scipy import ndimage
from progressive_boundary_loss import ProgressiveBoundaryLoss, AdaptiveBoundaryLoss, SoftIoULoss

def visualize_progressive_parameters():
    """可视化渐进式损失参数随epoch的变化"""
    
    # 创建渐进式损失实例
    progressive_loss = ProgressiveBoundaryLoss(
        boundary_dilate_start=9,
        boundary_dilate_end=1,
        warmup_epochs=50,
        total_epochs=400,
        boundary_weight_start=0.05,
        boundary_weight_end=1.0
    )
    
    epochs = range(0, 400, 5)
    dilate_sizes = []
    boundary_weights = []
    
    for epoch in epochs:
        dilate_size, boundary_weight = progressive_loss.get_progressive_params(epoch)
        dilate_sizes.append(dilate_size)
        boundary_weights.append(boundary_weight)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 膨胀尺寸变化
    ax1.plot(epochs, dilate_sizes, 'b-', linewidth=2, label='Boundary Dilation Size')
    ax1.axvline(x=50, color='r', linestyle='--', alpha=0.7, label='Warmup End')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Dilation Size (pixels)')
    ax1.set_title('Progressive Boundary Dilation Size')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 边界权重变化
    ax2.plot(epochs, boundary_weights, 'g-', linewidth=2, label='Boundary Weight')
    ax2.axvline(x=50, color='r', linestyle='--', alpha=0.7, label='Warmup End')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Weight')
    ax2.set_title('Progressive Boundary Weight')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('progressive_parameters.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return epochs, dilate_sizes, boundary_weights


def visualize_boundary_regions(gt_mask, dilate_sizes=[1, 3, 5, 7, 9]):
    """可视化不同膨胀尺寸下的边界区域"""
    
    fig, axes = plt.subplots(1, len(dilate_sizes) + 1, figsize=(15, 3))
    
    # 显示原始GT
    axes[0].imshow(gt_mask, cmap='gray')
    axes[0].set_title('Ground Truth')
    axes[0].axis('off')
    
    for i, dilate_size in enumerate(dilate_sizes):
        # 创建膨胀核
        kernel = np.ones((dilate_size*2+1, dilate_size*2+1))
        
        # 膨胀操作
        dilated_mask = ndimage.binary_dilation(gt_mask > 0.5, structure=kernel)
        
        # 边界区域 = 膨胀区域 - 原始目标区域
        boundary_mask = dilated_mask.astype(np.float32) - (gt_mask > 0.5).astype(np.float32)
        
        # 创建可视化图像：目标=白色，边界=灰色，背景=黑色
        vis_img = np.zeros_like(gt_mask)
        vis_img[gt_mask > 0.5] = 1.0  # 目标区域
        vis_img[boundary_mask > 0.5] = 0.5  # 边界区域
        
        axes[i+1].imshow(vis_img, cmap='gray', vmin=0, vmax=1)
        axes[i+1].set_title(f'Dilate Size: {dilate_size}')
        axes[i+1].axis('off')
    
    plt.tight_layout()
    plt.savefig('boundary_regions.png', dpi=300, bbox_inches='tight')
    plt.show()


def visualize_loss_comparison(pred, target, epochs=[0, 25, 50, 100, 200, 399]):
    """比较不同epoch下的损失值"""
    
    # 创建不同的损失函数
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
    
    adaptive_loss = AdaptiveBoundaryLoss(base_loss='iou')
    
    # 原始IoU损失
    from progressive_boundary_loss import SoftIoULoss
    original_loss = SoftIoULoss()
    
    progressive_losses = []
    adaptive_losses = []
    original_losses = []
    
    with torch.no_grad():
        for epoch in epochs:
            prog_loss = progressive_loss(pred, target, epoch)
            adapt_loss = adaptive_loss(pred, target, epoch)
            orig_loss = original_loss(torch.sigmoid(pred), target)
            
            progressive_losses.append(prog_loss.item())
            adaptive_losses.append(adapt_loss.item())
            original_losses.append(orig_loss.item())
    
    # 绘制比较图
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    x = np.arange(len(epochs))
    width = 0.25
    
    ax.bar(x - width, progressive_losses, width, label='Progressive Loss', alpha=0.8)
    ax.bar(x, adaptive_losses, width, label='Adaptive Loss', alpha=0.8)
    ax.bar(x + width, original_losses, width, label='Original IoU Loss', alpha=0.8)
    
    ax.set_xlabel('Training Epochs')
    ax.set_ylabel('Loss Value')
    ax.set_title('Loss Function Comparison Across Epochs')
    ax.set_xticks(x)
    ax.set_xticklabels(epochs)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('loss_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return progressive_losses, adaptive_losses, original_losses


def create_sample_target_mask(size=(128, 128), num_targets=3):
    """创建示例目标掩码"""
    mask = np.zeros(size, dtype=np.float32)
    
    # 随机放置一些目标
    np.random.seed(42)
    for _ in range(num_targets):
        # 随机中心点
        center_x = np.random.randint(20, size[0] - 20)
        center_y = np.random.randint(20, size[1] - 20)
        
        # 随机尺寸
        radius = np.random.randint(8, 15)
        
        # 创建圆形目标
        y, x = np.ogrid[:size[0], :size[1]]
        mask_circle = (x - center_y) ** 2 + (y - center_x) ** 2 <= radius ** 2
        mask[mask_circle] = 1.0
    
    return mask


def demonstrate_progressive_training_effect():
    """演示渐进式训练的效果"""
    
    # 创建示例数据
    target_mask = create_sample_target_mask()
    
    # 模拟训练过程中的预测结果（逐渐改善）
    epochs_to_show = [0, 25, 50, 100, 200, 399]
    
    fig, axes = plt.subplots(3, len(epochs_to_show), figsize=(18, 10))
    
    progressive_loss = ProgressiveBoundaryLoss(
        boundary_dilate_start=7,
        boundary_dilate_end=1,
        warmup_epochs=50,
        total_epochs=400,
        boundary_weight_start=0.1,
        boundary_weight_end=1.0,
        target_weight=2.0
    )
    
    for i, epoch in enumerate(epochs_to_show):
        # 模拟预测结果（随着epoch增加质量提高）
        noise_level = max(0.1, 1.0 - epoch / 400.0)
        pred_mask = target_mask + np.random.normal(0, noise_level * 0.3, target_mask.shape)
        pred_mask = np.clip(pred_mask, 0, 1)
        
        # 获取当前epoch的渐进参数
        dilate_size, boundary_weight = progressive_loss.get_progressive_params(epoch)
        
        # 获取边界掩码
        kernel = np.ones((dilate_size*2+1, dilate_size*2+1))
        dilated_mask = ndimage.binary_dilation(target_mask > 0.5, structure=kernel)
        boundary_mask = dilated_mask.astype(np.float32) - (target_mask > 0.5).astype(np.float32)
        
        # 创建权重可视化
        weight_mask = (target_mask > 0.5).astype(np.float32) * 2.0  # 目标区域
        weight_mask += boundary_mask * boundary_weight  # 边界区域
        weight_mask += (1 - (target_mask > 0.5).astype(np.float32) - boundary_mask) * 1.0  # 背景
        weight_mask = np.clip(weight_mask, 0, None)
        
        # 显示目标掩码
        axes[0, i].imshow(target_mask, cmap='gray')
        axes[0, i].set_title(f'Target (Epoch {epoch})')
        axes[0, i].axis('off')
        
        # 显示预测结果
        axes[1, i].imshow(pred_mask, cmap='gray')
        axes[1, i].set_title(f'Prediction\n(Noise: {noise_level:.2f})')
        axes[1, i].axis('off')
        
        # 显示权重掩码
        axes[2, i].imshow(weight_mask, cmap='viridis')
        axes[2, i].set_title(f'Weight Mask\n(Dilate: {dilate_size}, BW: {boundary_weight:.2f})')
        axes[2, i].axis('off')
    
    # 添加行标签
    axes[0, 0].text(-0.1, 0.5, 'Ground Truth', transform=axes[0, 0].transAxes, 
                    fontsize=12, va='center', ha='right', rotation=90)
    axes[1, 0].text(-0.1, 0.5, 'Prediction', transform=axes[1, 0].transAxes, 
                    fontsize=12, va='center', ha='right', rotation=90)
    axes[2, 0].text(-0.1, 0.5, 'Loss Weight', transform=axes[2, 0].transAxes, 
                    fontsize=12, va='center', ha='right', rotation=90)
    
    plt.tight_layout()
    plt.savefig('progressive_training_effect.png', dpi=300, bbox_inches='tight')
    plt.show()


def analyze_loss_behavior():
    """分析不同损失函数的行为特性"""
    
    # 创建示例数据
    target_mask = create_sample_target_mask(size=(64, 64), num_targets=2)
    target_tensor = torch.from_numpy(target_mask).unsqueeze(0).unsqueeze(0)
    
    # 创建不同质量的预测结果
    prediction_qualities = ['Poor', 'Medium', 'Good']
    noise_levels = [0.8, 0.4, 0.1]
    
    fig, axes = plt.subplots(len(prediction_qualities), 4, figsize=(16, 12))
    
    progressive_loss = ProgressiveBoundaryLoss()
    original_loss = SoftIoULoss()
    
    for i, (quality, noise) in enumerate(zip(prediction_qualities, noise_levels)):
        # 生成预测
        pred_mask = target_mask + np.random.normal(0, noise * 0.5, target_mask.shape)
        pred_mask = np.clip(pred_mask, 0, 1)
        pred_tensor = torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0)
        
        # 计算不同epoch的损失
        early_epoch = 10
        late_epoch = 300
        
        prog_loss_early = progressive_loss(pred_tensor, target_tensor, early_epoch).item()
        prog_loss_late = progressive_loss(pred_tensor, target_tensor, late_epoch).item()
        orig_loss = original_loss(pred_tensor, target_tensor).item()
        
        # 获取边界可视化
        dilate_early, weight_early = progressive_loss.get_progressive_params(early_epoch)
        dilate_late, weight_late = progressive_loss.get_progressive_params(late_epoch)
        
        # 显示结果
        axes[i, 0].imshow(target_mask, cmap='gray')
        axes[i, 0].set_title(f'{quality} - Ground Truth')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(pred_mask, cmap='gray')
        axes[i, 1].set_title(f'{quality} - Prediction')
        axes[i, 1].axis('off')
        
        # 损失比较柱状图
        losses = [prog_loss_early, prog_loss_late, orig_loss]
        labels = [f'Prog(E{early_epoch})', f'Prog(E{late_epoch})', 'Original']
        colors = ['lightblue', 'darkblue', 'orange']
        
        bars = axes[i, 2].bar(labels, losses, color=colors, alpha=0.7)
        axes[i, 2].set_title(f'{quality} - Loss Comparison')
        axes[i, 2].set_ylabel('Loss Value')
        axes[i, 2].grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, loss in zip(bars, losses):
            height = bar.get_height()
            axes[i, 2].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{loss:.3f}', ha='center', va='bottom')
        
        # 边界容忍度可视化
        boundary_params = [dilate_early, dilate_late]
        epoch_labels = [f'Epoch {early_epoch}', f'Epoch {late_epoch}']
        
        axes[i, 3].bar(epoch_labels, boundary_params, color=['lightgreen', 'darkgreen'], alpha=0.7)
        axes[i, 3].set_title(f'{quality} - Boundary Tolerance')
        axes[i, 3].set_ylabel('Dilation Size')
        axes[i, 3].grid(True, alpha=0.3)
        
        for j, (label, param) in enumerate(zip(epoch_labels, boundary_params)):
            axes[i, 3].text(j, param + 0.1, f'{param}px', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('loss_behavior_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def main():
    """主函数：运行所有可视化"""
    
    print("=== Progressive Boundary Loss Visualization ===")
    print("\n1. Visualizing progressive parameters...")
    epochs, dilate_sizes, boundary_weights = visualize_progressive_parameters()
    
    print("\n2. Visualizing boundary regions...")
    sample_mask = create_sample_target_mask(size=(100, 100), num_targets=2)
    visualize_boundary_regions(sample_mask)
    
    print("\n3. Demonstrating progressive training effect...")
    demonstrate_progressive_training_effect()
    
    print("\n4. Analyzing loss behavior...")
    analyze_loss_behavior()
    
    print("\n5. Comparing loss functions...")
    # 创建示例预测和目标
    target = torch.randint(0, 2, (1, 1, 128, 128)).float()
    pred = torch.randn(1, 1, 128, 128)  # 未经sigmoid的logits
    
    prog_losses, adapt_losses, orig_losses = visualize_loss_comparison(pred, target)
    
    print("\n=== Summary ===")
    print("Progressive Boundary Loss offers:")
    print("- Gradual tightening of boundary constraints")
    print("- Adaptive tolerance based on training progress")
    print("- Improved convergence for infrared small target detection")
    print("\nGenerated visualization files:")
    print("- progressive_parameters.png")
    print("- boundary_regions.png")
    print("- progressive_training_effect.png")
    print("- loss_behavior_analysis.png")
    print("- loss_comparison.png")


if __name__ == "__main__":
    main()