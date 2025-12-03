import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from torchvision.models.segmentation import deeplabv3_resnet101

from dataset.cityscapes import CityscapesMTL
from torch.optim.lr_scheduler import PolynomialLR


class SemanticDeepLab(nn.Module):
    """
    单任务语义分割 DeepLab 模型
    基于 ResNet101 + ASPP 架构
    """
    def __init__(self, num_classes=19, pretrained=True):
        super().__init__()
        
        # 加载 torchvision DeepLabv3-ResNet101 backbone + ASPP
        base = deeplabv3_resnet101(pretrained=pretrained, progress=True)
        self.backbone = base.backbone
        
        classifier = getattr(base, "classifier", None)
        if classifier is None:
            raise RuntimeError("deeplabv3_resnet101 classifier not found")
        
        # ASPP 模块
        self.aspp = classifier[0]
        
        # 冻结 BatchNorm 层
        for m in self.aspp.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        
        # ASPP 输出通道数为 256
        aspp_out_ch = 256
        
        # 语义分割解码器
        self.sem_head = nn.Sequential(
            nn.Conv2d(aspp_out_ch, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )
    
    def forward(self, x):
        # x: [N, 3, H, W]
        feats = self.backbone(x)['out']
        feats = self.aspp(feats)
        
        # 上采样到输入分辨率
        feats_upsampled = F.interpolate(
            feats, size=x.shape[-2:], 
            mode='bilinear', 
            align_corners=False
        )
        
        sem_logits = self.sem_head(feats_upsampled)  # [N, num_classes, H, W]
        return sem_logits


def train():
    device = "cuda"
    os.makedirs("./training_logs", exist_ok=True)
    os.makedirs("./res_ckpt/semantic_only", exist_ok=True)
    
    # 数据集
    dataset = CityscapesMTL(
        "/home/zoupenglang/models/multi-loss/data",
        split="train",
        resize=None  # 使用数据增强，不固定resize
    )
    
    loader = DataLoader(
        dataset, 
        batch_size=4,  # 单任务可以用更大的batch size
        shuffle=True,
        num_workers=4, 
        pin_memory=True, 
        drop_last=True
    )
    
    # 模型
    model = SemanticDeepLab(num_classes=19).to(device)
    
    # 优化器
    optim = torch.optim.SGD(
        model.parameters(), 
        lr=2.5e-3, 
        momentum=0.9,
        weight_decay=1e-4,
        nesterov=True
    )
    
    # 学习率调度器 - Polynomial decay
    num_epochs = 100
    total_steps = len(loader) * num_epochs
    scheduler = PolynomialLR(optim, total_iters=total_steps, power=0.9)
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler()
    
    # 训练历史记录
    hist = {
        'epoch': [],
        'loss_sem': [],
        'lr': []
    }
    
    global_step = 0
    
    for epoch in range(num_epochs):
        model.train()
        ep_sem = []
        
        bar = tqdm(loader, desc=f"Epoch {epoch}/{num_epochs}")
        for img, sem, offsets, depth in bar:
            # 只需要图像和语义标签
            img = img.to(device)
            sem = sem.to(device)
            
            with torch.cuda.amp.autocast():
                pred_sem = model(img)
                
                # 确保分辨率一致
                H, W = sem.shape[-2:]
                if pred_sem.shape[-2:] != (H, W):
                    pred_sem = F.interpolate(
                        pred_sem, (H, W), 
                        mode='bilinear', 
                        align_corners=False
                    )
                
                # 语义分割交叉熵损失
                loss_sem = F.cross_entropy(pred_sem, sem, ignore_index=255)
            
            # 反向传播
            optim.zero_grad()
            scaler.scale(loss_sem).backward()
            scaler.step(optim)
            scaler.update()
            
            ep_sem.append(loss_sem.item())
            
            # 更新进度条
            bar.set_postfix({
                'loss': f'{loss_sem.item():.4f}',
                'lr': f'{optim.param_groups[0]["lr"]:.6f}'
            })
            
            scheduler.step()
            global_step += 1
        
        # 记录 epoch 统计
        epoch_loss = np.mean(ep_sem)
        hist['epoch'].append(epoch)
        hist['loss_sem'].append(epoch_loss)
        hist['lr'].append(optim.param_groups[0]['lr'])
        
        print(f"\n========== Epoch {epoch} Summary ==========")
        print(f"Semantic Loss: {epoch_loss:.4f}")
        print(f"Learning Rate: {optim.param_groups[0]['lr']:.6f}")
        print("===========================================\n")
        
        # 每10个epoch保存一次模型
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optim.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': epoch_loss,
                'history': hist
            }
            torch.save(
                checkpoint, 
                f"./res_ckpt/semantic_only/checkpoint_epoch{epoch}.pth"
            )
            print(f"Checkpoint saved at epoch {epoch}")
    
    # 保存最终模型
    torch.save(model.state_dict(), "./res_ckpt/semantic_only/final_model.pth")
    
    # 保存训练历史
    np.save("./training_logs/semantic_only_history.npy", hist)
    
    print("Training Finished!")
    print(f"Final Loss: {hist['loss_sem'][-1]:.4f}")


if __name__ == "__main__":
    train()