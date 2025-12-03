import os
import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.cityscapes import CityscapesMTL
from ins_train import InstanceDeepLab

from sklearn.cluster import DBSCAN
from hdbscan import HDBSCAN


# 在文件顶部添加
INSTANCE_TRAIN_IDS = {11, 12, 13, 14, 15, 16, 17, 18}  # 实例类别的 trainId

# ======================================================
# Instance Segmentation 评估函数（与 eval.py 完全一致）
# ======================================================
def extract_gt_instances_fast(inst_ids, sem_train, disp, device):
    """
    快速提取 GT 实例（混合 numpy + GPU）
    返回: list of {mask_flat, depth_m}，mask_flat 是展平的 GPU tensor
    """
    H, W = inst_ids.shape
    fB = 498.0
    
    inst_ids_flat = inst_ids.flatten()
    sem_flat = sem_train.flatten()
    disp_flat = disp.flatten()
    
    # 实例类别掩码
    inst_class_mask = np.isin(sem_train, list({11, 12, 13, 14, 15, 16, 17, 18}))
    
    unique_ids = np.unique(inst_ids)
    instances = []
    
    for uid in unique_ids:
        if uid <= 0 or uid == 255:
            continue
        
        mask = (inst_ids == uid)
        if not (mask & inst_class_mask).any():
            continue
        
        mask_flat = mask.flatten()
        
        # 估算深度
        disp_inst = disp_flat[mask_flat]
        valid_disp = disp_inst[disp_inst > 0]
        depth_m = fB / max(np.median(valid_disp), 1e-3) if len(valid_disp) > 0 else 1e6
        
        instances.append({
            "mask_flat": torch.from_numpy(mask_flat).to(device),
            "depth_m": float(depth_m)
        })
    
    return instances


def offsets_to_instances_fast(pred_offsets, img_shape, sem_train_np,
                               eps=8.0, min_samples=50, max_pixels=100000):
    """
    使用 GT 语义分割辅助的实例分割评估
    
    Args:
        pred_offsets: [2, H, W] 预测的归一化偏移量
        img_shape: (H, W)
        sem_train_np: [H, W] GT 语义分割 (trainId)
    """
    device = pred_offsets.device
    H, W = img_shape
    
    # ★ 关键修改：使用 GT 语义分割来确定实例类别像素
    inst_class_mask = np.isin(sem_train_np, list(INSTANCE_TRAIN_IDS))
    inst_class_mask_tensor = torch.from_numpy(inst_class_mask).to(device)
    
    ys, xs = torch.where(inst_class_mask_tensor)
    n_pixels = ys.shape[0]
    
    if n_pixels < min_samples:
        return []
    
    # 获取这些像素的偏移量
    dx = pred_offsets[0, ys, xs]
    dy = pred_offsets[1, ys, xs]
    
    # 反归一化偏移量
    dx_pixels = dx / 2.0 * W
    dy_pixels = dy / 2.0 * H
    center_x = xs.float() + dx_pixels
    center_y = ys.float() + dy_pixels
    
    # 采样加速
    if n_pixels > max_pixels:
        indices = torch.randperm(n_pixels, device=device)[:max_pixels]
        center_x = center_x[indices]
        center_y = center_y[indices]
        ys = ys[indices]
        xs = xs[indices]
        n_pixels = max_pixels
    
    # 转 CPU 进行聚类
    coords = torch.stack([center_x, center_y], dim=1).cpu().numpy()
    ys_np, xs_np = ys.cpu().numpy(), xs.cpu().numpy()
    
    # # HDBSCAN 聚类
    # clusterer = HDBSCAN(
    #     min_cluster_size=50,
    #     min_samples=10,
    #     cluster_selection_epsilon=8.0,
    #     n_jobs=-1
    # )
    # labels = clusterer.fit_predict(coords)
    # DBSCAN 聚类
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(coords)
    
    if labels.max() < 0:
        return []
    
    instances = []
    for lab in range(labels.max() + 1):
        cluster_mask = (labels == lab)
        if cluster_mask.sum() < 10:
            continue
        
        cys, cxs = ys_np[cluster_mask], xs_np[cluster_mask]
        
        mask_flat = torch.zeros(H * W, dtype=torch.bool, device=device)
        mask_flat[cys * W + cxs] = True
        
        score = float(cluster_mask.sum()) / 1000.0
        
        instances.append({
            "mask_flat": mask_flat,
            "score": min(score, 1.0)
        })
    
    return instances


def compute_batch_iou_fast_chunked(pred_masks, gt_masks, chunk_size=500):
    """
    分块批量 IoU 计算，避免 OOM
    pred_masks / gt_masks: list of (H*W,) bool tensors on GPU
    """
    n_pred, n_gt = len(pred_masks), len(gt_masks)
    if n_pred == 0 or n_gt == 0:
        return np.zeros((n_pred, n_gt))
    
    # 初始化结果矩阵（在 CPU 上）
    iou_matrix = np.zeros((n_pred, n_gt), dtype=np.float32)
    
    # 分块处理预测
    for i in range(0, n_pred, chunk_size):
        end_i = min(i + chunk_size, n_pred)
        pred_chunk = torch.stack([pred_masks[j].float() for j in range(i, end_i)])
        
        # 分块处理 GT
        for j in range(0, n_gt, chunk_size):
            end_j = min(j + chunk_size, n_gt)
            gt_chunk = torch.stack([gt_masks[k].float() for k in range(j, end_j)])
            
            # 计算这个块的 IoU
            pred_flat = pred_chunk.view(end_i - i, -1)
            gt_flat = gt_chunk.view(end_j - j, -1)
            
            intersection = torch.mm(pred_flat, gt_flat.t())
            pred_sum = pred_flat.sum(dim=1, keepdim=True)
            gt_sum = gt_flat.sum(dim=1, keepdim=True)
            union = pred_sum + gt_sum.t() - intersection
            
            iou_chunk = (intersection / (union + 1e-6)).cpu().numpy()
            iou_matrix[i:end_i, j:end_j] = iou_chunk
            
            # 清理 GPU 内存
            del pred_flat, gt_flat, intersection, union, iou_chunk, gt_chunk
            torch.cuda.empty_cache()
        
        del pred_chunk
        torch.cuda.empty_cache()
    
    return iou_matrix


def compute_ap_fast_with_iou_matrix(preds, gts, iou_matrix, iou_thresh=0.5, max_dist=None):
    """
    使用预计算的 IoU 矩阵计算 AP（避免重复计算）
    """
    # 距离过滤
    if max_dist is not None:
        valid_indices = [i for i, g in enumerate(gts) if g["depth_m"] <= max_dist]
        if len(valid_indices) == 0:
            return 0.0
        gts = [gts[i] for i in valid_indices]
        iou_matrix = iou_matrix[:, valid_indices]
    
    n_gt = len(gts)
    if n_gt == 0 or len(preds) == 0:
        return 0.0
    
    # 贪婪匹配
    tp = np.zeros(len(preds))
    gt_matched = np.zeros(n_gt, dtype=bool)
    
    for i in range(len(preds)):
        ious = iou_matrix[i].copy()
        ious[gt_matched] = 0
        best_iou, best_j = ious.max(), ious.argmax()
        
        if best_iou >= iou_thresh:
            tp[i] = 1
            gt_matched[best_j] = True
    
    # PR 曲线 -> AP
    tp_cum = np.cumsum(tp)
    fp_cum = np.arange(1, len(preds) + 1) - tp_cum
    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum + 1e-6)
    
    # VOC-style 11点 AP
    ap = sum(precision[recall >= t].max() if (recall >= t).any() else 0 
             for t in np.linspace(0, 1, 11)) / 11
    return ap


def compute_mean_ap(all_preds, all_gts):
    """
    内存高效版本：分块计算 IoU，重用矩阵
    返回: AP, AP50, AP100m, AP50m
    """
    # 合并所有图片的实例
    preds = [p for img_preds in all_preds for p in img_preds]
    gts = [g for img_gts in all_gts for g in img_gts]
    
    if len(gts) == 0 or len(preds) == 0:
        return 0.0, 0.0, 0.0, 0.0
    
    # 按 score 排序
    preds = sorted(preds, key=lambda x: -x["score"])
    
    print(f"  总预测实例: {len(preds)}, 总GT实例: {len(gts)}")
    print(f"  开始分块计算 IoU 矩阵...")
    
    # ★ 关键：分块计算 IoU 矩阵（避免 OOM）
    iou_matrix = compute_batch_iou_fast_chunked(
        [p["mask_flat"] for p in preds],
        [g["mask_flat"] for g in gts],
        chunk_size=500  # 每次处理 500 个实例
    )
    
    print(f"  IoU 矩阵计算完成，开始计算 AP 指标...")
    
    # 重用 IoU 矩阵计算不同指标
    ap_list = [compute_ap_fast_with_iou_matrix(preds, gts, iou_matrix, iou_thresh=t) 
               for t in np.arange(0.5, 1.0, 0.05)]
    AP = float(np.mean(ap_list))
    
    AP50 = compute_ap_fast_with_iou_matrix(preds, gts, iou_matrix, iou_thresh=0.5)
    AP100m = compute_ap_fast_with_iou_matrix(preds, gts, iou_matrix, iou_thresh=0.5, max_dist=100.0)
    AP50m = compute_ap_fast_with_iou_matrix(preds, gts, iou_matrix, iou_thresh=0.5, max_dist=50.0)
    
    return AP, AP50, AP100m, AP50m


# ======================================================
# MAIN EVAL
# ======================================================
def evaluate():
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    
    # ===============================
    # 数据加载
    # ===============================
    root = "/home/zoupenglang/models/multi-loss/data"
    dataset = CityscapesMTL(root, "val", resize=(2048, 1024), return_raw=True)
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=False,
        num_workers=4, 
        pin_memory=True
    )
    
    # ===============================
    # 模型加载
    # ===============================
    model = InstanceDeepLab().to(device)
    ckpt_path = "/home/zoupenglang/models/multi-loss/res_ckpt/instance_only2/final_model.pth"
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
    all_pred_instances = []
    all_gt_instances = []
    
    # id->trainId 映射
    id_to_trainid = {
        0: 255, 1: 255, 2: 255, 3: 255, 4: 255, 5: 255, 6: 255,
        7: 0, 8: 1, 9: 255, 10: 255, 11: 2, 12: 3, 13: 4,
        14: 255, 15: 255, 16: 255, 17: 5, 18: 255, 19: 6, 20: 7,
        21: 8, 22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14,
        28: 15, 29: 255, 30: 255, 31: 16, 32: 17, 33: 18
    }
    id_map = np.ones(256, dtype=np.uint8) * 255
    for k, v in id_to_trainid.items():
        if 0 <= k < 256:
            id_map[k] = v
    
    print("\n开始评估实例分割模型...")
    print(f"使用模型: {ckpt_path}")
    
    # ===============================
    # 主循环 (推理 + 指标计算)
    # ===============================
    with torch.no_grad():
        for idx, (img, sem, offsets, _, raw_data) in enumerate(tqdm(loader, desc="评估中")):
            img = img.to(device, non_blocking=True).float()
            
            # 从 dataloader 获取原始数据（已经是 numpy 数组）
            gt_disp = raw_data['disp_raw'][0].numpy()  # [0] 去掉 batch 维度，已经除以 256.0
            inst_raw = raw_data['inst_raw'][0].numpy()
            sem_raw = raw_data['sem_raw'][0].numpy()
            
            sem_train_np = id_map[np.clip(sem_raw, 0, 255).astype(np.uint8)]
            
            # 模型前向
            pred_inst = model(img)
            H, W = img.shape[-2:]
            pred_inst = F.interpolate(pred_inst, (H, W), mode='bilinear', align_corners=False)
            
            # Instance Segmentation
            gt_inst = extract_gt_instances_fast(inst_raw.astype(np.int32), sem_train_np, gt_disp, device)
            pred_inst_list = offsets_to_instances_fast(pred_inst[0], (H, W), sem_train_np)
            
            all_gt_instances.append(gt_inst)
            all_pred_instances.append(pred_inst_list)
            
            # 定期清理 GPU 缓存
            if idx % 50 == 0:
                torch.cuda.empty_cache()

            if idx < 5:
                dx = pred_inst[0, 0].flatten()
                dy = pred_inst[0, 1].flatten()
                dx_pixels = dx / 2.0 * W
                dy_pixels = dy / 2.0 * H
                offset_mag = torch.sqrt(dx_pixels**2 + dy_pixels**2)
                
                print(f"\n[Debug] Image {idx}:")
                print(f"  Pred offset (normalized) range: dx=[{dx.min():.4f}, {dx.max():.4f}], dy=[{dy.min():.4f}, {dy.max():.4f}]")
                print(f"  Pred offset (pixels) range: [{offset_mag.min():.1f}, {offset_mag.max():.1f}] px")
                print(f"  Pixels with |offset| > 5px: {(offset_mag > 5.0).sum().item()}")
                print(f"  GT instances: {len(gt_inst)}, Pred instances: {len(pred_inst_list)}")
            
    
    # ===============================
    # 计算 Instance AP
    # ===============================
    print("\n计算 Instance AP...")
    AP, AP50, AP100m, AP50m = compute_mean_ap(all_pred_instances, all_gt_instances)
    
    # ===============================
    # 输出结果
    # ===============================
    print("\n" + "="*50)
    print("   Instance Segmentation Evaluation Results")
    print("="*50)
    print(f"\n【Instance Segmentation】")
    print(f"  AP:     {AP*100:.2f}%")
    print(f"  AP50:   {AP50*100:.2f}%")
    print(f"  AP100m: {AP100m*100:.2f}%")
    print(f"  AP50m:  {AP50m*100:.2f}%")
    print("="*50 + "\n")
    
    # ===============================
    # 保存结果
    # ===============================
    results = {
        "AP": AP, 
        "AP50": AP50, 
        "AP100m": AP100m, 
        "AP50m": AP50m
    }
    
    save_path = "./training_logs/instance_only_eval_results.npy"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, results)
    print(f"评估结果已保存到: {save_path}")


if __name__ == "__main__":
    evaluate()

