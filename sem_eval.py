import os
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.cityscapes import CityscapesMTL
from sem_train import SemanticDeepLab


# ======================================================
# 高效混淆矩阵统计 (fast_hist)
# ======================================================
def fast_hist(pred, label, num_classes, ignore_index=255):
    """
    快速计算混淆矩阵：
    - pred, label: torch tensors (H, W)
    - 返回 num_classes×num_classes 的矩阵
    """
    mask = (label != ignore_index)
    hist = torch.bincount(
        num_classes * label[mask].to(torch.int64) + pred[mask],
        minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)
    return hist


def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ===============================
    # 数据加载
    # ===============================
    root = "/home/zoupenglang/models/multi-loss/data"
    dataset = CityscapesMTL(root, "val", resize=(2048, 1024))
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=False,
        num_workers=8,           # 提高I/O并行度
        pin_memory=True,
        prefetch_factor=4
    )
    
    # ===============================
    # 模型加载
    # ===============================
    model = SemanticDeepLab(num_classes=19).to(device)
    ckpt_path = "/home/zoupenglang/models/multi-loss/res_ckpt/semantic_only/final_model.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"模型文件未找到: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    # ===============================
    # 指标累积器
    # ===============================
    num_classes = 19
    hist_sum = torch.zeros((num_classes, num_classes), dtype=torch.float64)
    
    print("开始高效评估语义分割模型...")
    
    # ===============================
    # 主循环 (推理 + 混淆矩阵)
    # ===============================
    with torch.no_grad():
        for img, sem, _, _ in tqdm(loader, desc="评估中"):
            img = img.to(device).float()
            sem = sem.to(device).long()
            
            # 推理
            pred_logits = model(img)
            
            # 尺寸对齐
            H, W = sem.shape[-2:]
            if pred_logits.shape[-2:] != (H, W):
                pred_logits = F.interpolate(pred_logits, (H, W),
                                            mode='bilinear', align_corners=False)
            
            pred_label = pred_logits.argmax(1).squeeze(0)
            hist_sum += fast_hist(pred_label.cpu(), sem[0].cpu(), num_classes)
    
    # ===============================
    # 计算 mIoU / Pixel Accuracy
    # ===============================
    intersection = torch.diag(hist_sum)
    union = hist_sum.sum(1) + hist_sum.sum(0) - intersection
    iou = intersection / union
    pixel_acc = intersection.sum() / hist_sum.sum()
    
    valid_iou = iou[~torch.isnan(iou)]
    mean_iou = valid_iou.mean().item()
    
    # ===============================
    # 打印结果
    # ===============================
    class_names = [
        'road', 'sidewalk', 'building', 'wall', 'fence',
        'pole', 'traffic light', 'traffic sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck',
        'bus', 'train', 'motorcycle', 'bicycle'
    ]
    
    print("\n" + "="*70)
    print("语义分割评估结果 (高效版)")
    print("="*70)
    print(f"\n总体指标:")
    print(f"  mIoU (mean IoU):        {mean_iou:.4f} ({mean_iou*100:.2f}%)")
    print(f"  Pixel Accuracy:         {pixel_acc:.4f} ({pixel_acc*100:.2f}%)")
    
    print(f"\n每个类别的 IoU:")
    print("-"*70)
    for cls_id, name in enumerate(class_names):
        val = iou[cls_id].item()
        if np.isnan(val):
            print(f"  {name:20s}: N/A")
        else:
            print(f"  {name:20s}: {val:.4f} ({val*100:.2f}%)")
    
    print("="*70 + "\n")
    
    # ===============================
    # 保存结果
    # ===============================
    results = {
        'mean_miou': mean_iou,
        'pixel_acc': pixel_acc.item(),
        'class_iou': {
            class_names[i]: None if np.isnan(iou[i].item()) else iou[i].item()
            for i in range(num_classes)
        }
    }
    
    save_path = "./training_logs/semantic_eval_fast.npy"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, results)
    print(f"评估结果已保存到: {save_path}")


if __name__ == "__main__":
    evaluate()
