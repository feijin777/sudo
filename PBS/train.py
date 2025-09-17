import argparse
import time
import timeit
from torch.autograd import Variable
from torch.utils.data import DataLoader
from net import Net, create_net_with_progressive_loss
from dataset import *
import matplotlib.pyplot as plt
from metrics import *
from losses import *
import numpy as np
import os
from PIL import Image

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from torch.utils.tensorboard import SummaryWriter  

def save_checkpoint(state, save_path):
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    torch.save(state, save_path)
    return save_path

class ImprovedTrainer(object):
    def __init__(self, opt):
        assert opt.mode == 'train' or opt.mode == 'test'
 
        self.mode = opt.mode
        
        seed = opt.seed
        def seed_worker(seed=42):
            random.seed(seed)
            np.random.seed(seed)
            os.environ['PYTHONHASHSEED'] = str(seed)
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        
        seed_worker(seed)
        g = torch.Generator()
        g.manual_seed(seed)

        self.trainset = opt.trainset
        train_set = DataSetLoader(dataset_dir=opt.dataset_dir, dataset_name=opt.trainset, 
                                 patch_size=opt.patchSize, mode='train', img_norm_cfg=opt.img_norm_cfg)
        self.train_loader = DataLoader(dataset=train_set, num_workers=opt.num_workers, 
                                      batch_size=opt.batchSize, shuffle=True, 
                                      worker_init_fn=seed_worker, generator=g)

        self.val_loaders = {}
        self.best_metric_mIoU = {}
        self.best_metric_nIoU = {}
        for dkey in args.testset:
            valset = DataSetLoader(dataset_dir=opt.dataset_dir, dataset_name=dkey, patch_size=None, 
                                  mode='val' if dkey == args.trainset else 'test', img_norm_cfg=opt.img_norm_cfg)
            self.val_loaders[dkey] = DataLoader(valset, 1, drop_last=False, num_workers=opt.num_workers, 
                                              shuffle=False, worker_init_fn=seed_worker, generator=g)
            self.best_metric_mIoU[dkey] = 0.
            self.best_metric_nIoU[dkey] = 0.

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        
        # =================== 渐进式损失配置 ===================
        loss_config = self._build_loss_config(opt)
        
        # 创建带有渐进式损失的模型
        if loss_config and opt.loss_type != 'original':
            self.model = create_net_with_progressive_loss(model_name=opt.model, loss_config=loss_config).to(device)
            print(f"Using {opt.loss_type} loss with config:")
            for key, value in loss_config.items():
                if key != 'loss_type':
                    print(f"  {key}: {value}")
        else:
            self.model = Net(model_name=opt.model).to(device)
            print("Using original loss function")
        # =========================================================

        self.epoch_state = 0        
        if opt.resume:
            self._load_checkpoint(opt.resume)
        if opt.pretrained:
            self._load_pretrained(opt.pretrained)
            
        self.model = torch.nn.DataParallel(self.model)

        # 优化器设置
        self._setup_optimizer(opt)
        
        self.opt = opt 
        
        # 可视化和记录设置
        if self.mode == 'train':
            self.savename = opt.name + '-' + time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())) + '-' + opt.trainset 
            self.writer = SummaryWriter(f'./tf-logs/{self.savename}')
            self.save_folder = f'./weights/{self.savename}'
            if not osp.exists(self.save_folder):
                os.makedirs(self.save_folder)
                
            # 损失追踪和风险监控
            self.loss_history = []
            self.boundary_weight_history = []
            self.dilate_size_history = []
            self.risk_indicators = []
    
    def _build_loss_config(self, opt):
        if not hasattr(opt, 'loss_type') or opt.loss_type == 'original':
            return None
            
        loss_config = {
            'loss_type': opt.loss_type,
            'base_loss': getattr(opt, 'base_loss', 'iou'),
            'total_epochs': opt.epochs
        }
        
        if opt.loss_type == 'progressive':
            loss_config.update({
                'boundary_dilate_start': getattr(opt, 'boundary_dilate_start', 7),
                'boundary_dilate_end': getattr(opt, 'boundary_dilate_end', 1),
                'warmup_epochs': getattr(opt, 'warmup_epochs', 50),
                'boundary_weight_start': getattr(opt, 'boundary_weight_start', 0.1),
                'boundary_weight_end': getattr(opt, 'boundary_weight_end', 1.0),
                'target_weight': getattr(opt, 'target_weight', 2.0),
                'kernel_type': getattr(opt, 'kernel_type', 'square'),
                'weight_schedule': getattr(opt, 'weight_schedule', 'linear'),
                'adaptive_weight': getattr(opt, 'adaptive_weight', False),
                'balance_factor': getattr(opt, 'balance_factor', 0.5)
            })
        
        return loss_config
    
    def _load_checkpoint(self, resume_paths):
        for resume_pth in resume_paths:
            if self.opt.dataset_name in resume_pth and self.opt.model in resume_pth:
                ckpt = torch.load(resume_pth, map_location='cpu')
                self.model.load_state_dict(ckpt['state_dict'])
                self.epoch_state = ckpt['epoch']
                if 'loss_history' in ckpt:
                    self.loss_history = ckpt['loss_history']
                if 'boundary_weight_history' in ckpt:
                    self.boundary_weight_history = ckpt['boundary_weight_history']
                if 'dilate_size_history' in ckpt:
                    self.dilate_size_history = ckpt['dilate_size_history']
                
                print(f"Resumed from epoch {self.epoch_state}")
                break
    
    def _load_pretrained(self, pretrained_paths):
        for pretrained_pth in pretrained_paths:
            if self.opt.dataset_name in pretrained_pth and self.opt.model in pretrained_pth:
                ckpt = torch.load(pretrained_pth, map_location='cpu')
                self.model.load_state_dict(ckpt['state_dict'])
                print(f"Loaded pretrained model from {pretrained_pth}")
                break
    
    def _setup_optimizer(self, opt):
        if opt.model == 'SCTransNet' and opt.optimizer_name == 'Adam':
            opt.optimizer_settings = {'lr': 0.001}
            opt.scheduler_name = 'CosineAnnealingLRw10'
            opt.scheduler_settings = {'epochs': opt.epochs, 'eta_min': 1e-5, 'last_epoch': -1}
        elif opt.optimizer_name == 'Adam':
            opt.optimizer_settings = {'lr': 5e-4}
            opt.scheduler_name = 'MultiStepLR'
            opt.scheduler_settings = {'epochs':400, 'step': [200, 300], 'gamma': 0.1}
            opt.scheduler_settings['epochs'] = opt.epochs  
        elif opt.optimizer_name == 'Adagrad':
            opt.optimizer_settings = {'lr': 0.05}
            opt.scheduler_name = 'CosineAnnealingLR'
            opt.scheduler_settings = {'epochs':1500, 'min_lr':1e-5}
            opt.scheduler_settings['epochs'] = opt.epochs
        else:
            raise NotImplementedError
            
        opt.epochs = opt.scheduler_settings['epochs']
        self.optimizer, self.scheduler = get_optimizer(self.model, opt.optimizer_name, opt.scheduler_name, 
                                                      opt.optimizer_settings, opt.scheduler_settings)

    def train(self, epoch):
        tic = timeit.default_timer()

        self.model.train()
        train_loss = 0
        
        # 记录渐进参数和风险指标
        current_dilate, current_boundary_weight, current_progress = None, None, None
        if hasattr(self.model.module, 'get_current_loss_params'):
            current_dilate, current_boundary_weight, current_progress = self.model.module.get_current_loss_params(epoch)
            if current_dilate is not None:
                self.dilate_size_history.append(current_dilate)
                self.boundary_weight_history.append(current_boundary_weight)
                
                # 记录到tensorboard
                self.writer.add_scalar('progressive/dilate_size', current_dilate, epoch)
                self.writer.add_scalar('progressive/boundary_weight', current_boundary_weight, epoch)
                self.writer.add_scalar('progressive/progress', current_progress, epoch)
                
                print(f"Epoch {epoch}: dilate_size={current_dilate}, boundary_weight={current_boundary_weight:.3f}, progress={current_progress:.3f}")

        batch_losses = []
        for i, (data, mask, positive, negative) in enumerate(self.train_loader):
            batch = data.shape[0]
            data = data.to(self.device)
            labels = mask.to(self.device)

            pred = self.model.forward(data)

            # 计算损失，传递epoch参数
            if hasattr(self.model.module, 'loss_needs_epoch') and self.model.module.loss_needs_epoch:
                loss = self.model.module.loss(pred, labels, epoch)
            else:
                loss = self.model.module.loss(pred, labels)
            
            # 检查损失异常
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Abnormal loss detected at epoch {epoch}, batch {i}")
                continue
                
            train_loss += loss.detach().cpu()
            batch_losses.append(loss.item())
            
            self.optimizer.zero_grad()
            loss.backward()        
            
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()

        self.scheduler.step()
        train_loss /= len(self.train_loader)
        
        # 记录损失历史和风险评估
        self.loss_history.append(train_loss.item())
        risk_score = self._assess_training_risk(batch_losses, epoch, current_progress)
        self.risk_indicators.append(risk_score)
        
        # 记录到tensorboard
        self.writer.add_scalar('train_loss', train_loss, epoch)
        self.writer.add_scalar('risk/training_risk', risk_score, epoch)
        
        # 损失异常检测
        if len(self.loss_history) > 10:
            recent_losses = self.loss_history[-10:]
            if train_loss.item() > np.mean(recent_losses) + 2 * np.std(recent_losses):
                print(f"Warning: Potential training instability detected at epoch {epoch}")

        toc = timeit.default_timer()
        print('Train epoch {:03d} on {}, loss: {:.4f}, risk: {:.3f}, time elapsed {}:{}s.'.format(
            epoch, self.trainset, train_loss, risk_score, int((toc - tic) // 60), int(toc - tic) % 60))
    
    def _assess_training_risk(self, batch_losses, epoch, progress):
        if len(batch_losses) == 0:
            return 0.0
            
        # 计算批次内损失方差
        loss_variance = np.var(batch_losses)
        
        # 计算损失异常值比例
        mean_loss = np.mean(batch_losses)
        std_loss = np.std(batch_losses)
        outlier_ratio = np.sum(np.abs(batch_losses - mean_loss) > 2 * std_loss) / len(batch_losses)
        
        # 进度相关风险
        progress_factor = 1.0 if progress is None else max(0.1, 1.0 - progress)
        
        # 综合风险评分
        risk_score = (loss_variance * 0.4 + outlier_ratio * 0.6) * progress_factor
        
        return min(1.0, risk_score)
    
    def test(self, epoch):
        self.model.eval()

        for dkey in self.val_loaders.keys():
            tic = timeit.default_timer()
            
            fn_mIoU = mIoU() 
            fn_PD_FA = PD_FA()
                        
            with torch.no_grad():
                for i, (data, mask, size, _) in enumerate(self.val_loaders[dkey]):
        
                    data = data.to(self.device)
                    pred = self.model.forward(data)                    
                    pred = pred[:, :, :size[0], :size[1]]
                    mask = mask[:, :, :size[0], :size[1]]
                    fn_mIoU.update((pred > self.opt.threshold).cpu(), mask)
                    fn_PD_FA.update((pred[0, 0, :, :] > self.opt.threshold).cpu(), mask[0, 0, :, :], size)     
                
            eval_pixAcc, eval_mIoU = fn_mIoU.get()
            eval_Pd, eval_Fa = fn_PD_FA.get()
            _, eval_nIoU = fn_mIoU.get_single()

            if self.mode == 'train':
                # 记录评估指标
                self.writer.add_scalar(f'eval-{dkey}-pixAcc', eval_pixAcc * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-mIoU', eval_mIoU * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-nIoU', eval_nIoU * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-Pd', eval_Pd * 1e2, epoch)
                self.writer.add_scalar(f'eval-{dkey}-Fa', eval_Fa * 1e6, epoch)

                # 保存最佳模型
                if eval_mIoU > self.best_metric_mIoU[dkey]:
                    self.best_metric_mIoU[dkey] = eval_mIoU
                    self._save_best_checkpoint(epoch, eval_pixAcc, eval_mIoU, eval_nIoU, eval_Pd, eval_Fa, dkey, 'mIoU')
                    
                if eval_nIoU > self.best_metric_nIoU[dkey]:
                    self.best_metric_nIoU[dkey] = eval_nIoU
                    self._save_best_checkpoint(epoch, eval_pixAcc, eval_mIoU, eval_nIoU, eval_Pd, eval_Fa, dkey, 'nIoU')
                        
            toc = timeit.default_timer()
            print('Eval on {}, time elapsed {}:{}s.'.format(dkey, int((toc - tic) // 60), int(toc - tic) % 60))
            print('pixAcc: {:.2f}  mIoU: {:.2f} (Best: {:.2f})  nIoU: {:.2f} (Best: {:.2f})  Pd: {:.2f}  Fa: {:.2f}'.format(
                eval_pixAcc * 1e2, eval_mIoU * 1e2, self.best_metric_mIoU[dkey] * 1e2,
                eval_nIoU * 1e2, self.best_metric_nIoU[dkey] * 1e2, eval_Pd * 1e2, eval_Fa * 1e6))
            print('')
    
    def _save_best_checkpoint(self, epoch, pixAcc, mIoU, nIoU, Pd, Fa, dataset_key, metric_type):
        """保存最佳检查点"""
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': self.model.module.state_dict(),
            'eval_pixAcc': pixAcc, 
            'eval_mIoU': mIoU, 
            'eval_nIoU': nIoU, 
            'eval_Pd': Pd, 
            'eval_Fa': Fa,
            'loss_history': self.loss_history,
            'boundary_weight_history': self.boundary_weight_history,
            'dilate_size_history': self.dilate_size_history,
            'risk_indicators': self.risk_indicators,
            'loss_config': self.opt.__dict__ if hasattr(self.opt, 'loss_type') else None}, 
            osp.join(self.save_folder, f'best_{metric_type}_on_{dataset_key}.pth.tar'))
        
        # 记录日志
        with open(osp.join(self.save_folder, f'metrics_{metric_type}_on_{dataset_key}.log'), 'a') as f:
            f.write('{} - {:04d}\t - pixAcc {:.4f}\t - mIoU {:.4f}\t nIoU {:.4f}\t - PD {:.4f}\t - FA {:.4f}\n' .
                format(time.strftime('%Y-%m-%d-%H-%M-%S',time.localtime(time.time())), 
                      epoch, pixAcc * 1e2, mIoU * 1e2, nIoU * 1e2, Pd * 1e2, Fa * 1e6))
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.loss_history:
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'Training Analysis - {self.savename}', fontsize=14)
        
        epochs = range(len(self.loss_history))
        
        # 损失曲线
        axes[0, 0].plot(epochs, self.loss_history, 'b-', linewidth=2)
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 渐进参数
        if self.boundary_weight_history and self.dilate_size_history:
            ax1 = axes[0, 1]
            ax2 = ax1.twinx()
            
            epochs_prog = range(len(self.boundary_weight_history))
            line1 = ax1.plot(epochs_prog, self.boundary_weight_history, 'g-', linewidth=2, label='Boundary Weight')
            line2 = ax2.plot(epochs_prog, self.dilate_size_history, 'r-', linewidth=2, label='Dilate Size')
            
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Boundary Weight', color='g')
            ax2.set_ylabel('Dilate Size', color='r')
            ax1.set_title('Progressive Parameters')
            
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax1.legend(lines, labels, loc='center right')
        
        # 风险指标
        if self.risk_indicators:
            axes[1, 0].plot(range(len(self.risk_indicators)), self.risk_indicators, 'orange', linewidth=2)
            axes[1, 0].set_title('Training Risk Assessment')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Risk Score')
            axes[1, 0].grid(True, alpha=0.3)
            
            # 添加风险阈值线
            axes[1, 0].axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='High Risk Threshold')
            axes[1, 0].legend()
        
        # 损失稳定性分析
        if len(self.loss_history) > 20:
            window_size = 10
            rolling_std = []
            for i in range(window_size, len(self.loss_history)):
                window_losses = self.loss_history[i-window_size:i]
                rolling_std.append(np.std(window_losses))
            
            axes[1, 1].plot(range(window_size, len(self.loss_history)), rolling_std, 'purple', linewidth=2)
            axes[1, 1].set_title('Loss Stability (Rolling Std)')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss Std Dev')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(osp.join(self.save_folder, 'training_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch BasicIRSTD train with Progressive Boundary Loss")
    parser.add_argument("--model", default='BasicUNet_plus', help="model name")    
    parser.add_argument("--name", default='progressive_boundary', help="experiment description")     
    parser.add_argument("--trainset", default='IRSTD-1K', help="training dataset")
    parser.add_argument("--testset", default='IRSTD-1K', help="testing dataset")
    parser.add_argument("--dataset_dir", default='/home/pc/work/BasicIRSTD-main/data', type=str, help="dataset directory")
    parser.add_argument("--batchSize", type=int, default=16, help="Training batch size")
    parser.add_argument("--patchSize", type=int, default=256, help="Training patch size")
    parser.add_argument("--epochs", type=int, default=400, help="Number of epochs")
    parser.add_argument("--optimizer_name", default='Adam', type=str, help="optimizer name")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for test")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--mode", type=str, default='train', help="train or test")
    parser.add_argument("--test_freq", type=int, default=10, help="test frequency")
    parser.add_argument("--num_workers", type=int, default=0, help="number of workers")
    
    # 图像归一化参数
    parser.add_argument("--img_norm_cfg", default=None, type=dict, help="img normalization config")
    parser.add_argument("--img_norm_cfg_mean", default=None, type=float, help="mean for normalization")
    parser.add_argument("--img_norm_cfg_std", default=None, type=float, help="std for normalization")
    
    # 渐进式损失参数
    parser.add_argument("--loss_type", default='progressive', choices=['progressive', 'adaptive', 'original'],
                        help="Loss type: progressive, adaptive, or original")
    parser.add_argument("--base_loss", default='iou', choices=['iou', 'bce', 'focal'],
                        help="Base loss function")
    parser.add_argument("--boundary_dilate_start", type=int, default=7,
                        help="Initial boundary dilation size")
    parser.add_argument("--boundary_dilate_end", type=int, default=1,
                        help="Final boundary dilation size")
    parser.add_argument("--warmup_epochs", type=int, default=50,
                        help="Number of warmup epochs")
    parser.add_argument("--boundary_weight_start", type=float, default=0.1,
                        help="Initial boundary region weight")
    parser.add_argument("--boundary_weight_end", type=float, default=1.0,
                        help="Final boundary region weight")
    parser.add_argument("--target_weight", type=float, default=2.0,
                        help="Target region weight")
    parser.add_argument("--kernel_type", default='circle', choices=['square', 'circle', 'ellipse'],
                        help="Dilation kernel type")
    parser.add_argument("--weight_schedule", default='cosine', choices=['linear', 'cosine', 'exponential'],
                        help="Weight scheduling strategy")
    parser.add_argument("--adaptive_weight", action='store_true',
                        help="Enable adaptive weight adjustment")
    parser.add_argument("--balance_factor", type=float, default=0.5,
                        help="Balance factor to prevent over-focus on boundaries")
    
    # 检查点和预训练模型
    parser.add_argument("--resume", default=None, type=str, help="Resume from checkpoints")
    parser.add_argument("--pretrained", default=None, type=str, help="Load pretrained checkpoints")
    
    args = parser.parse_args()
    args.testset = args.testset.split('/')

    # 设置图像归一化配置
    if args.img_norm_cfg_mean is not None and args.img_norm_cfg_std is not None:
        args.img_norm_cfg = dict(mean=args.img_norm_cfg_mean, std=args.img_norm_cfg_std)

    # 多数据集训练循环
    for itrainset in ['IRSTD-1K', 'NUAA-SIRST', 'NUDT-SIRST']:
        args.trainset = itrainset
        args.testset = [itrainset]

        print('/' * 80)
        print(f'Training on {itrainset} with {args.loss_type} loss')
        print('/' * 80)
        
        # 显示配置信息
        if args.loss_type != 'original':
            print(f"\nProgressive Loss Configuration:")
            print(f"  Loss Type: {args.loss_type}")
            print(f"  Base Loss: {args.base_loss}")
            print(f"  Boundary Dilate: {args.boundary_dilate_start} -> {args.boundary_dilate_end}")
            print(f"  Warmup Epochs: {args.warmup_epochs}")
            print(f"  Boundary Weight: {args.boundary_weight_start} -> {args.boundary_weight_end}")
            print(f"  Target Weight: {args.target_weight}")
            print(f"  Kernel Type: {args.kernel_type}")
            print(f"  Weight Schedule: {args.weight_schedule}")
            print(f"  Balance Factor: {args.balance_factor}")

        # 创建训练器
        trainer = ImprovedTrainer(args)

        if trainer.mode == 'train':
            print('\n========== Training ===========')
            for epoch in range(trainer.epoch_state, args.epochs):
                trainer.train(epoch)

                if (epoch + 1) % args.test_freq == 0:
                    print('-' * 50)
                    trainer.test(epoch)
            
            # 绘制训练曲线
            trainer.plot_training_curves()

        print('\n========== Final Inference ===========')
        if hasattr(trainer, 'inference'):
            trainer.inference()
        
        print(f'Training completed for {itrainset}!')
        print('=' * 80)
