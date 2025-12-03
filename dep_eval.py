import os
import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.cityscapes import CityscapesMTL
from dep_train import DepthDeepLab


# ★ Cityscapes 相机参数 (用于 metric inverse depth <-> disparity 转换)
FB_CITYSCAPES = 2262.0 * 0.209  # focal * baseline ≈ 472.758


def compute_disparity_errors(pred_inv_depth, gt_disp_tensor):
    """
    ★ modified for disparity-space evaluation
    在 disparity 空间计算误差，与论文 Table 2 对齐
    
    pred_inv_depth: 模型输出的 metric inverse depth (1/m)
    gt_disp_tensor: GT disparity (px)
    
    转换公式: disp_pred = pred_inv_depth * fB
    
    返回: mean_error, rms_error (单位: px)
    """
    if pred_inv_depth.dim() == 3:
        pred_inv_depth = pred_inv_depth.squeeze(0)
    
    # 有效像素掩码（disparity > 0）
    valid = gt_disp_tensor > 0
    if valid.sum() == 0:
        return 0.0, 0.0
    
    # ★ 将模型输出的 metric inverse depth 转换为 disparity
    # disp = inv_depth * fB
    pred_disp = pred_inv_depth * FB_CITYSCAPES
    
    # 在 disparity 空间计算误差
    diff = pred_disp[valid] - gt_disp_tensor[valid]
    mean_error = diff.abs().mean().item()
    rms_error = torch.sqrt((diff ** 2).mean()).item()
    
    return mean_error, rms_error


def evaluate():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # ===============================
    # 数据加载
    # ===============================
    root = "/home/zoupenglang/models/multi-loss/data"
    dataset = CityscapesMTL(root, "val", resize=(2048, 1024), return_raw=True)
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
    model = DepthDeepLab().to(device)
    ckpt_path = "/home/zoupenglang/models/multi-loss/res_ckpt/depth_only/final_model.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"模型文件未找到: {ckpt_path}")
    
    # 加载checkpoint（可能是完整checkpoint或纯state_dict）
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        # 完整的checkpoint格式
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"从checkpoint加载模型 (epoch {checkpoint.get('epoch', 'unknown')})")
    else:
        # 纯state_dict格式
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # ===============================
    # 指标累积器
    # ===============================
    mean_err_list = []
    rms_err_list = []
    
    print("开始评估深度估计模型...")
    print(f"使用模型: {ckpt_path}")
    
    # ===============================
    # 主循环 (推理 + 指标计算)
    # ===============================
    with torch.no_grad():
        for idx, (img, sem, offsets, _, raw_data) in enumerate(tqdm(loader, desc="评估中")):
            img = img.to(device, non_blocking=True).float()
            
            # 从 dataloader 获取原始 disparity 数据
            gt_disp = raw_data['disp_raw'][0].numpy()  # [0] 去掉 batch 维度，已经除以 256.0
            gt_disp_tensor = torch.from_numpy(gt_disp).to(device, non_blocking=True)
            
            
            # 推理
            pred_depth = model(img)
            
            # 尺寸对齐
            H, W = gt_disp_tensor.shape
            if pred_depth.shape[-2:] != (H, W):
                pred_depth = F.interpolate(
                    pred_depth, (H, W), 
                    mode='bilinear', 
                    align_corners=False
                )
            
            # ★ 计算 disparity 空间误差（与论文 Table 2 对齐）
            mean_e, rms_e = compute_disparity_errors(pred_depth[0], gt_disp_tensor)
            mean_err_list.append(mean_e)
            rms_err_list.append(rms_e)
    
    # ===============================
    # 汇总统计（与eval.py完全一致）
    # ===============================
    mean_error = np.mean(mean_err_list)
    rms_error = np.mean(rms_err_list)
    
    # ===============================
    # 打印结果
    # ===============================
    print("\n" + "="*50)
    print("   ★ Depth Evaluation Results (Disparity Space)")
    print("="*50)
    print(f"\n评估样本数: {len(mean_err_list)}")
    print(f"\n【Depth (Disparity)】")
    print(f"  Mean Error: {mean_error:.2f} px")
    print(f"  RMS Error:  {rms_error:.2f} px")
    print("="*50 + "\n")
    
    # ===============================
    # 保存结果
    # ===============================
    results = {
        'num_samples': len(mean_err_list),
        'disparity_mean_err_px': float(mean_error),   # ★ 单位: px
        'disparity_rms_err_px': float(rms_error),     # ★ 单位: px
        'per_image_mean_errors': mean_err_list,
        'per_image_rms_errors': rms_err_list
    }
    
    save_path = "./training_logs/depth_only_eval_results.npy"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, results)
    print(f"评估结果已保存到: {save_path}")


if __name__ == "__main__":
    evaluate()

