import matplotlib.pyplot as plt
import numpy as np
import torch
import seaborn as sns
from progressive_boundary_loss import ProgressiveBoundaryLoss, AdaptiveBoundaryLoss
import cv2
from matplotlib.patches import Circle, Rectangle
from matplotlib.gridspec import GridSpec

plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (15, 10)

class ProgressiveLossVisualizer:
    """渐进式边界损失可视化工具"""
    
    def __init__(self):
        self.fig = None
        self.axes = None
        
    def visualize_parameter_schedules(self, configs_list, total_epochs=400):
        """
        可视化不同配置下的参数变化曲线
        
        Args:
            configs_list: 配置列表，每个配置包含参数设置和名称
            total_epochs: 总训练轮数
        """
        epochs = np.arange(0, total_epochs)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Progressive Boundary Loss Parameter Schedules', fontsize=16)
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, config in enumerate(configs_list):
            color = colors[i % len(colors)]
            label = config['name']
            
            # 创建损失实例
            loss_fn = ProgressiveBoundaryLoss(**config['params'])
            
            # 计算参数变化
            dilate_sizes = []
            boundary_weights = []
            progresses = []
            
            for epoch in epochs:
                dilate, weight, progress = loss_fn.get_progressive_params(epoch)
                dilate_sizes.append(dilate)
                boundary_weights.append(weight)
                progresses.append(progress)
            
            # 绘制膨胀尺寸变化
            axes[0, 0].plot(epochs, dilate_sizes, color=color, label=label, linewidth=2)
            axes[0, 0].set_title('Boundary Dilation Size')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Dilation Size (pixels)')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # 绘制边界权重变化
            axes[0, 1].plot(epochs, boundary_weights, color=color, label=label, linewidth=2)
            axes[0, 1].set_title('Boundary Weight')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Weight')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
            
            # 绘制进度变化
            axes[0, 2].plot(epochs, progresses, color=color, label=label, linewidth=2)
            axes[0, 2].set_title('Training Progress')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].set_ylabel('Progress (0-1)')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # 绘制不同调度策略对比
        self._plot_schedule_comparison(axes[1, 0])
        
        # 绘制风险分析
        self._plot_risk_analysis(axes[1, 1], configs_list)
        
        # 绘制建议参数范围
        self._plot_parameter_recommendations(axes[1, 2])
        
        plt.tight_layout()
        plt.savefig('progressive_loss_parameters.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_schedule_comparison(self, ax):
        """比较不同权重调度策略"""
        epochs = np.linspace(0, 1, 100)
        
        # 线性调度
        linear = epochs
        
        # 余弦调度
        cosine = 0.5 * (1 - np.cos(np.pi * epochs))
        
        # 指数调度
        exponential = epochs ** 2
        
        ax.plot(epochs, linear, label='Linear', linewidth=2)
        ax.plot(epochs, cosine, label='Cosine', linewidth=2)
        ax.plot(epochs, exponential, label='Exponential', linewidth=2)
        
        ax.set_title('Weight Schedule Strategies')
        ax.set_xlabel('Training Progress (0-1)')
        ax.set_ylabel('Schedule Function Output')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_risk_analysis(self, ax, configs_list):
        """风险分析图"""
        # 模拟不同配置的风险评分
        risk_categories = ['Boundary\nDrift', 'Over-focus\nBoundary', 'Slow\nConvergence', 'Training\nInstability']
        
        risk_scores = []
        labels = []
        
        for config in configs_list:
            params = config['params']
            labels.append(config['name'])
            
            # 计算风险评分（简化模型）
            drift_risk = max(0, params.get('boundary_dilate_start', 7) - 5) / 10
            focus_risk = params.get('boundary_weight_end', 1.0) / 2.0
            convergence_risk = max(0, 200 - params.get('warmup_epochs', 50)) / 200
            stability_risk = abs(params.get('target_weight', 2.0) - 2.0) / 2.0
            
            risk_scores.append([drift_risk, focus_risk, convergence_risk, stability_risk])
        
        risk_scores = np.array(risk_scores)
        
        # 创建热图
        im = ax.imshow(risk_scores.T, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_yticks(range(len(risk_categories)))
        ax.set_yticklabels(risk_categories)
        ax.set_title('Risk Assessment Heatmap')
        
        # 添加数值标签
        for i in range(len(risk_categories)):
            for j in range(len(labels)):
                text = ax.text(j, i, f'{risk_scores[j, i]:.2f}', 
                              ha="center", va="center", color="black", fontsize=10)
        
        plt.colorbar(im, ax=ax, shrink=0.8, label='Risk Level (0-1)')
    
    def _plot_parameter_recommendations(self, ax):
        """参数推荐图"""
        param_names = ['Dilate Start', 'Dilate End', 'Warmup Epochs', 'Boundary Weight End', 'Target Weight']
        recommended_ranges = [(5, 9), (1, 3), (30, 80), (0.5, 1.5), (1.5, 3.0)]
        current_defaults = [7, 1, 50, 1.0, 2.0]
        
        y_pos = np.arange(len(param_names))
        
        # 绘制推荐范围
        for i, (min_val, max_val) in enumerate(recommended_ranges):
            ax.barh(y_pos[i], max_val - min_val, left=min_val, alpha=0.3, color='green', label='Recommended Range' if i == 0 else "")
            ax.plot(current_defaults[i], y_pos[i], 'ro', markersize=8, label='Current Default' if i == 0 else "")
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(param_names)
        ax.set_xlabel('Parameter Value')
        ax.set_title('Parameter Recommendations')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='x')
    
    def visualize_boundary_masks(self, mask_size=(64, 64), dilate_sizes=[1, 3, 5, 7, 9]):
        """
        可视化不同膨胀尺寸下的边界掩码
        """
        # 创建示例mask
        mask = np.zeros(mask_size, dtype=np.uint8)
        center = (mask_size[0]//2, mask_size[1]//2)
        cv2.circle(mask, center, 15, 1, -1)  # 圆形目标
        
        fig, axes = plt.subplots(2, len(dilate_sizes), figsize=(15, 6))
        fig.suptitle('Boundary Mask Visualization with Different Dilation Sizes', fontsize=14)
        
        for i, dilate_size in enumerate(dilate_sizes):
            # Square kernel
            kernel_sq = np.ones((dilate_size*2+1, dilate_size*2+1), dtype=np.uint8)
            dilated_sq = cv2.dilate(mask, kernel_sq, iterations=1)
            boundary_sq = dilated_sq - mask
            
            # Circle kernel
            kernel_circle = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size*2+1, dilate_size*2+1))
            dilated_circle = cv2.dilate(mask, kernel_circle, iterations=1)
            boundary_circle = dilated_circle - mask
            
            # 显示方形核结果
            axes[0, i].imshow(boundary_sq + mask*2, cmap='viridis', alpha=0.8)
            axes[0, i].set_title(f'Square Kernel\nDilate={dilate_size}')
            axes[0, i].axis('off')
            
            # 显示圆形核结果
            axes[1, i].imshow(boundary_circle + mask*2, cmap='viridis', alpha=0.8)
            axes[1, i].set_title(f'Circle Kernel\nDilate={dilate_size}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig('boundary_masks_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_loss_landscape(self, configs_list, total_epochs=400):
        """
        可视化损失变化趋势
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Progressive Loss Behavior Analysis', fontsize=16)
        
        epochs = np.arange(0, total_epochs)
        
        for config in configs_list:
            loss_fn = ProgressiveBoundaryLoss(**config['params'])
            
            # 模拟损失变化（简化）
            simulated_losses = []
            boundary_contributions = []
            target_contributions = []
            
            for epoch in epochs:
                dilate, weight, progress = loss_fn.get_progressive_params(epoch)
                
                # 模拟损失组件（基于经验公式）
                base_loss = 0.8 * np.exp(-epoch / 100) + 0.1  # 基础损失下降
                boundary_contrib = weight * (0.3 * np.exp(-epoch / 150) + 0.05)
                target_contrib = 2.0 * (0.5 * np.exp(-epoch / 80) + 0.02)
                
                total_loss = base_loss + boundary_contrib + target_contrib
                
                simulated_losses.append(total_loss)
                boundary_contributions.append(boundary_contrib)
                target_contributions.append(target_contrib)
            
            # 绘制总损失
            axes[0, 0].plot(epochs, simulated_losses, label=config['name'], linewidth=2)
            
            # 绘制边界损失贡献
            axes[0, 1].plot(epochs, boundary_contributions, label=config['name'], linewidth=2)
            
            # 绘制目标损失贡献
            axes[1, 0].plot(epochs, target_contributions, label=config['name'], linewidth=2)
        
        axes[0, 0].set_title('Total Loss Evolution')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('Boundary Loss Contribution')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Boundary Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('Target Loss Contribution')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Target Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 敏感性分析
        self._plot_sensitivity_analysis(axes[1, 1])
        
        plt.tight_layout()
        plt.savefig('loss_landscape_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_sensitivity_analysis(self, ax):
        """参数敏感性分析"""
        # 模拟不同参数对性能的影响
        param_variations = np.linspace(0.5, 2.0, 50)
        
        # 模拟性能指标（IoU）
        boundary_weight_effect = 0.8 + 0.15 * np.sin(2 * np.pi * (param_variations - 1)) * np.exp(-(param_variations - 1)**2 / 0.5)
        target_weight_effect = 0.85 - 0.1 * np.abs(param_variations - 1.8) ** 1.5
        dilate_start_effect = 0.82 + 0.1 * np.exp(-(param_variations - 1.2)**2 / 0.3)
        
        ax.plot(param_variations, boundary_weight_effect, label='Boundary Weight', linewidth=2)
        ax.plot(param_variations, target_weight_effect, label='Target Weight', linewidth=2)
        ax.plot(param_variations, dilate_start_effect, label='Dilate Start (normalized)', linewidth=2)
        
        ax.set_title('Parameter Sensitivity Analysis')
        ax.set_xlabel('Parameter Value (normalized)')
        ax.set_ylabel('Simulated IoU Performance')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='Default')


def main():
    """主函数：运行所有可视化"""
    
    # 定义不同的配置进行对比
    configs = [
        {
            'name': 'Conservative',
            'params': {
                'boundary_dilate_start': 5,
                'boundary_dilate_end': 1,
                'warmup_epochs': 80,
                'boundary_weight_start': 0.05,
                'boundary_weight_end': 0.8,
                'target_weight': 1.5,
                'weight_schedule': 'linear'
            }
        },
        {
            'name': 'Standard',
            'params': {
                'boundary_dilate_start': 7,
                'boundary_dilate_end': 1,
                'warmup_epochs': 50,
                'boundary_weight_start': 0.1,
                'boundary_weight_end': 1.0,
                'target_weight': 2.0,
                'weight_schedule': 'linear'
            }
        },
        {
            'name': 'Aggressive',
            'params': {
                'boundary_dilate_start': 9,
                'boundary_dilate_end': 1,
                'warmup_epochs': 30,
                'boundary_weight_start': 0.2,
                'boundary_weight_end': 1.5,
                'target_weight': 3.0,
                'weight_schedule': 'exponential'
            }
        },
        {
            'name': 'Cosine Schedule',
            'params': {
                'boundary_dilate_start': 7,
                'boundary_dilate_end': 1,
                'warmup_epochs': 50,
                'boundary_weight_start': 0.1,
                'boundary_weight_end': 1.0,
                'target_weight': 2.0,
                'weight_schedule': 'cosine'
            }
        }
    ]
    
    visualizer = ProgressiveLossVisualizer()
    
    print("Generating parameter schedule visualizations...")
    visualizer.visualize_parameter_schedules(configs, total_epochs=400)
    
    print("Generating boundary mask comparisons...")
    visualizer.visualize_boundary_masks()
    
    print("Generating loss landscape analysis...")
    visualizer.visualize_loss_landscape(configs)
    
    print("All visualizations completed! Check the generated PNG files.")
    
    # 输出调参建议
    print("\n" + "="*60)
    print("PARAMETER TUNING RECOMMENDATIONS")
    print("="*60)
    
    print("\n1. Boundary Dilation Start (5-9 recommended):")
    print("   - Smaller values (5-6): For clean datasets with clear boundaries")
    print("   - Larger values (8-9): For noisy datasets or when targets have irregular shapes")
    
    print("\n2. Warmup Epochs (30-80 recommended):")
    print("   - Shorter warmup (30-40): When you have good initialization or pretrained models")
    print("   - Longer warmup (60-80): For training from scratch or complex datasets")
    
    print("\n3. Weight Schedule:")
    print("   - Linear: Steady, predictable progression")
    print("   - Cosine: Gentle start and end, faster middle progression")
    print("   - Exponential: Slow start, rapid progression in later stages")
    
    print("\n4. Balance Factor (0.3-0.7 recommended):")
    print("   - Lower values (0.3-0.4): When you want to maintain focus on target regions")
    print("   - Higher values (0.6-0.7): When boundary precision is critical")
    
    print("\n5. Kernel Type:")
    print("   - Square: Traditional, works well for most cases")
    print("   - Circle: Better for round/blob-like targets")
    print("   - Ellipse: For elongated targets")


if __name__ == "__main__":
    main()