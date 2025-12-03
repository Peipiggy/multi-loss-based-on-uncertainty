import os
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt

from models.mtl_model import MTLDeepLab
from loss.automatic_weighted_loss import AutomaticWeightedLoss
from dataset.cityscapes import CityscapesMTL
from torch.optim.lr_scheduler import PolynomialLR


def masked_l1(pred, target, mask):
    """
    pred, target: [N, C, H, W]
    mask: [N, 1, H, W] (bool)
    """
    mask = mask.float()
    diff = (pred - target).abs() * mask
    denom = mask.sum() + 1e-6
    return diff.sum() / denom


def plot_training_curves(hist, save_dir="./training_logs"):
    """
    绘制训练过程中的各种曲线
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = hist['epoch']
    
    # 1. 绘制三个任务的loss曲线（分开保存）
    # Semantic Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_sem'], 'b-', linewidth=2, label='Semantic Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Semantic Segmentation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_semantic.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_semantic.png')}")
    
    # Instance Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_inst'], 'g-', linewidth=2, label='Instance Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Instance Segmentation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_instance.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_instance.png')}")
    
    # Depth Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_depth'], 'r-', linewidth=2, label='Depth Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Depth Estimation Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_depth.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_depth.png')}")
    
    # Total Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['loss_total'], 'purple', linewidth=2, label='Total Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Total Weighted Loss', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_total.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'loss_total.png')}")
    
    # 2. 绘制三个任务的权重变化曲线（三条线在一个图中）
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, hist['weight_sem'], 'b-', linewidth=2, label='Semantic Weight', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['weight_inst'], 'g-', linewidth=2, label='Instance Weight', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['weight_depth'], 'r-', linewidth=2, label='Depth Weight', marker='^', markersize=3, markevery=max(1, len(epochs)//20))
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Weight (1/σ²)', fontsize=12)
    plt.title('Task Weights Evolution (Automatic Weighted Loss)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'weights_all_tasks.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'weights_all_tasks.png')}")
    
    # 3. 绘制三个任务的不确定性参数学习曲线（分开保存）
    # Semantic Uncertainty
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['uncertainty_sem'], 'b-', linewidth=2, label='Semantic σ')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ)', fontsize=12)
    plt.title('Semantic Task Uncertainty Parameter', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_semantic.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_semantic.png')}")
    
    # Instance Uncertainty
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['uncertainty_inst'], 'g-', linewidth=2, label='Instance σ')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ)', fontsize=12)
    plt.title('Instance Task Uncertainty Parameter', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_instance.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_instance.png')}")
    
    # Depth Uncertainty
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, hist['uncertainty_depth'], 'r-', linewidth=2, label='Depth σ')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ)', fontsize=12)
    plt.title('Depth Task Uncertainty Parameter', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_depth.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_depth.png')}")
    
    # 额外：绘制所有不确定性参数在一个图中（便于对比）
    plt.figure(figsize=(12, 6))
    plt.plot(epochs, hist['uncertainty_sem'], 'b-', linewidth=2, label='Semantic σ', marker='o', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['uncertainty_inst'], 'g-', linewidth=2, label='Instance σ', marker='s', markersize=3, markevery=max(1, len(epochs)//20))
    plt.plot(epochs, hist['uncertainty_depth'], 'r-', linewidth=2, label='Depth σ', marker='^', markersize=3, markevery=max(1, len(epochs)//20))
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Uncertainty Parameter (σ)', fontsize=12)
    plt.title('All Tasks Uncertainty Parameters', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'uncertainty_all_tasks.png'), dpi=150)
    plt.close()
    print(f"✓ 已保存: {os.path.join(save_dir, 'uncertainty_all_tasks.png')}")
    
    print(f"\n所有训练曲线已保存到: {save_dir}")


def train():
    device = "cuda"
    os.makedirs("./training_logs", exist_ok=True)
    os.makedirs("./res_ckpt", exist_ok=True)

    # Dataset (resize 1024x512 仅作为示例；论文使用 random scale + crop)
    dataset = CityscapesMTL(
        "/home/zoupenglang/models/multi-loss/data",
        split="train",
        resize=(2048, 1024)
    )

    loader = DataLoader(dataset, batch_size=16, shuffle=True,
                        num_workers=16, pin_memory=True, drop_last=True)

    # Model
    model = MTLDeepLab().to(device)

    # AWL (classification, regression, regression)
    awl = AutomaticWeightedLoss(
        num=3,
    ).to(device)

    # Optimizer
    optim = torch.optim.SGD([
        {'params': model.parameters(), 'lr': 2.5e-3, 'weight_decay': 1e-4},
        {'params': awl.parameters(), 'lr': 2.5e-3, 'weight_decay': 0.0},
    ], momentum=0.9, nesterov=True)

    # Total steps for polynomial decay
    num_epochs = 500
    total_steps = len(loader) * num_epochs
    scheduler = PolynomialLR(optim, total_iters=total_steps, power=0.9)

    scaler = torch.cuda.amp.GradScaler()

    # Training history
    hist = {
        'epoch': [],
        'loss_total': [],
        'loss_sem': [],
        'loss_inst': [],
        'loss_depth': [],
        'weight_sem': [],
        'weight_inst': [],
        'weight_depth': [],
        'uncertainty_sem': [],
        'uncertainty_inst': [],
        'uncertainty_depth': [],
    }

    global_step = 0

    for epoch in range(num_epochs):
        model.train()
        ep_total, ep_sem, ep_inst, ep_depth = [], [], [], []

        bar = tqdm(loader)
        for img, sem, offsets, depth in bar:
            img = img.to(device)
            sem = sem.to(device)
            offsets = offsets.to(device)
            depth = depth.to(device)

            with torch.cuda.amp.autocast():
                pred_sem, pred_inst, pred_depth = model(img)

                # ensure same resolution
                H, W = sem.shape[-2:]
                if pred_sem.shape[-2:] != (H, W):
                    pred_sem = F.interpolate(pred_sem, (H, W), mode='bilinear', align_corners=False)
                    pred_inst = F.interpolate(pred_inst, (H, W), mode='bilinear', align_corners=False)
                    pred_depth = F.interpolate(pred_depth, (H, W), mode='bilinear', align_corners=False)

                # 1) Semantic CE loss
                loss_sem = F.cross_entropy(pred_sem, sem, ignore_index=255)

                # 2) Instance offset regression
                inst_mask = (offsets.abs().sum(dim=1, keepdim=True) > 1e-6)
                if inst_mask.sum() == 0:
                    loss_inst = torch.tensor(0., device=device)
                else:
                    loss_inst = masked_l1(pred_inst, offsets, inst_mask)

                # 3) Depth regression
                depth_mask = (depth > 0)
                if depth_mask.sum() == 0:
                    loss_depth = torch.tensor(0., device=device)
                else:
                    loss_depth = masked_l1(pred_depth, depth, depth_mask)

                # Combined Uncertainty-Weighted Loss
                loss = awl(loss_sem, loss_inst, loss_depth)

            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            ep_total.append(loss.item())
            ep_sem.append(loss_sem.item())
            ep_inst.append(loss_inst.item())
            ep_depth.append(loss_depth.item())

            bar.set_description(
                f"Epoch {epoch} | Total {loss.item():.3f} | Sem {loss_sem.item():.3f} "
                f"| Inst {loss_inst.item():.3f} | Depth {loss_depth.item():.3f}"
            )

            scheduler.step()
            global_step += 1

        # 记录 epoch 统计
        hist['epoch'].append(epoch)
        hist['loss_total'].append(np.mean(ep_total))
        hist['loss_sem'].append(np.mean(ep_sem))
        hist['loss_inst'].append(np.mean(ep_inst))
        hist['loss_depth'].append(np.mean(ep_depth))

        with torch.no_grad():
            # 根据 AutomaticWeightedLoss 的实现: params 是可学习参数
            # 权重公式: 0.5 / (params[i] ** 2)
            # 不确定性: params[i] ** 2 (对应 sigma^2)
            weights = 1 / (awl.params ** 2)

            hist['weight_sem'].append(weights[0].item())
            hist['weight_inst'].append(weights[1].item())
            hist['weight_depth'].append(weights[2].item())

            hist['uncertainty_sem'].append(awl.params[0].item())
            hist['uncertainty_inst'].append(awl.params[1].item())
            hist['uncertainty_depth'].append(awl.params[2].item())

        print(f"\n========== Epoch {epoch} Summary ==========")
        print(f"Total Loss: {hist['loss_total'][-1]:.4f}")
        print(f"Sem Loss:   {hist['loss_sem'][-1]:.4f}, weight {weights[0]:.4f}")
        print(f"Inst Loss:  {hist['loss_inst'][-1]:.4f}, weight {weights[1]:.4f}")
        print(f"Depth Loss: {hist['loss_depth'][-1]:.4f}, weight {weights[2]:.4f}")
        print("===========================================\n")

        torch.save(model.state_dict(), f"./res_ckpt/train_6/epoch_{epoch}.pth")
        
        # # 每50个epoch或最后一个epoch绘制一次曲线
        # if (epoch + 1) % 50 == 0 or epoch == num_epochs - 1:
        #     print("\n绘制训练曲线...")
        #     plot_training_curves(hist, save_dir="./training_logs")

    print("Training Finished!")
    
    # 训练结束后绘制最终的训练曲线
    print("\n" + "="*50)
    print("生成最终训练曲线...")
    print("="*50)
    plot_training_curves(hist, save_dir="./training_logs")
    
    # 保存训练历史数据
    np.save("./training_logs/training_history.npy", hist)
    print(f"✓ 训练历史数据已保存到: ./training_logs/training_history.npy")


if __name__ == "__main__":
    train()
