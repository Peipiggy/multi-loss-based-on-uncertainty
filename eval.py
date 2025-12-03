import os
import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.cityscapes import CityscapesMTL
from models.mtl_model import MTLDeepLab

from sklearn.cluster import DBSCAN


# Cityscapes 中有实例的 trainId
INSTANCE_TRAIN_IDS = torch.tensor([11, 12, 13, 14, 15, 16, 17, 18])


# ======================================================
# 1. Semantic Segmentation: mIoU
# ======================================================
def compute_miou_optimized(pred, label, num_classes=19, ignore_index=255):
    """GPU 优化版 mIoU"""
    mask = (label != ignore_index)
    pred, label = pred[mask], label[mask]
    
    inter_list, union_list = [], []
    for cls in range(num_classes):
        pred_i, label_i = (pred == cls), (label == cls)
        inter_list.append((pred_i & label_i).sum())
        union_list.append((pred_i | label_i).sum())
    
    inter_cpu = torch.stack(inter_list).cpu().numpy()
    union_cpu = torch.stack(union_list).cpu().numpy()
    
    valid = union_cpu > 0
    return (inter_cpu[valid] / union_cpu[valid]).mean() if valid.any() else 0.0


# ======================================================
# 2. Depth metrics (disparity 空间比较)
# ======================================================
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


# ======================================================
# 3. Instance Segmentation: 快速版本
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


def offsets_to_instances_fast(pred_sem, pred_offsets, sem_logits, 
                               eps=8.0, min_samples=50, max_pixels=100000):
    """
    快速版本：使用 DBSCAN（比 OPTICS 快 5-10 倍）
    支持像素采样以加速大图处理
    """
    device = pred_sem.device
    H, W = pred_sem.shape
    
    # GPU 上创建实例类别掩码
    inst_train_ids = INSTANCE_TRAIN_IDS.to(device)
    inst_mask = (pred_sem.unsqueeze(0) == inst_train_ids.view(-1, 1, 1)).any(dim=0)
    
    ys, xs = torch.where(inst_mask)
    n_pixels = ys.shape[0]
    
    if n_pixels < min_samples:
        return []
    
    # 计算投票中心（GPU）
    dx = pred_offsets[0, ys, xs]
    dy = pred_offsets[1, ys, xs]
    # 反归一化偏移量
    center_x = xs.float() + dx/2.0 * W
    center_y = ys.float() + dy/2.0 * H
    
    # 采样加速（如果像素太多）
    if n_pixels > max_pixels:
        indices = torch.randperm(n_pixels, device=device)[:max_pixels]
        center_x = center_x[indices]
        center_y = center_y[indices]
        ys = ys[indices]
        xs = xs[indices]
        n_pixels = max_pixels
    
    # 一次性转 CPU
    coords = torch.stack([center_x, center_y], dim=1).cpu().numpy()
    ys_np, xs_np = ys.cpu().numpy(), xs.cpu().numpy()
    
    # DBSCAN 聚类（比 OPTICS 快很多）
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(coords)
    
    if labels.max() < 0:
        return []
    
    # 语义概率用于 score
    sem_probs = F.softmax(sem_logits.detach(), dim=0)
    pred_sem_np = pred_sem.cpu().numpy()
    
    instances = []
    for lab in range(labels.max() + 1):
        cluster_mask = (labels == lab)
        if cluster_mask.sum() < 10:
            continue
        
        cys, cxs = ys_np[cluster_mask], xs_np[cluster_mask]
        
        # 类别多数投票
        cls_ids = pred_sem_np[cys, cxs]
        cls_trainId = np.bincount(cls_ids).argmax()
        if cls_trainId not in {11, 12, 13, 14, 15, 16, 17, 18}:
            continue
        
        # 创建展平的 mask（GPU）
        mask_flat = torch.zeros(H * W, dtype=torch.bool, device=device)
        mask_flat[cys * W + cxs] = True
        
        # score
        score = sem_probs[cls_trainId, cys, cxs].mean().item()
        
        instances.append({
            "mask_flat": mask_flat,
            "score": float(score)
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

    root = "/home/zoupenglang/models/multi-loss/data"
    dataset = CityscapesMTL(root, "val", resize=(2048, 1024), return_raw=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, 
                        num_workers=4, pin_memory=True)

    model = MTLDeepLab().to(device)
    model.load_state_dict(torch.load(
        "/home/zoupenglang/models/multi-loss/res_ckpt/train_6/epoch_499.pth",
        map_location=device
    ))
    model.eval()

    # 收集器
    miou_list, mean_err_list, rms_err_list = [], [], []
    all_pred_instances, all_gt_instances = [], []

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

    print("\n开始评估...")

    with torch.no_grad():
        for idx, (img, sem, _, _, raw_data) in enumerate(tqdm(loader, desc="评估")):
            img = img.to(device, non_blocking=True).float()
            sem = sem.to(device, non_blocking=True).long()
            
            # 从 dataloader 获取原始数据（已经是 numpy 数组）
            disp_raw = raw_data['disp_raw'][0].numpy()  # [0] 去掉 batch 维度
            inst_raw = raw_data['inst_raw'][0].numpy()
            sem_raw = raw_data['sem_raw'][0].numpy()
            
            gt_disp = disp_raw.astype(np.float32)  # 已经除以 256.0 了
            gt_disp_tensor = torch.from_numpy(gt_disp).to(device, non_blocking=True)
            sem_train_np = id_map[np.clip(sem_raw, 0, 255).astype(np.uint8)]

            # 模型前向
            pred_sem_logits, pred_inst, pred_depth, _ = model(img)
            H, W = sem.shape[-2:]
            pred_sem_logits = F.interpolate(pred_sem_logits, (H, W), mode='bilinear', align_corners=False)
            pred_inst = F.interpolate(pred_inst, (H, W), mode='bilinear', align_corners=False)
            pred_depth = F.interpolate(pred_depth, (H, W), mode='bilinear', align_corners=False)

            pred_label = pred_sem_logits.argmax(dim=1)[0]

            # Semantic mIoU
            miou_list.append(compute_miou_optimized(pred_label, sem[0]))

            # ★ Depth metrics（在 disparity 空间比较，与论文 Table 2 对齐）
            mean_e, rms_e = compute_disparity_errors(pred_depth[0], gt_disp_tensor)
            mean_err_list.append(mean_e)
            rms_err_list.append(rms_e)

            # # ★★★ 深度调试：只在前几张图打印统计信息 ★★★
            # if idx < 5:
            #     pred_inv_depth = pred_depth[0].squeeze()  # [H, W]
            #     valid_mask = gt_disp_tensor > 0
                
            #     # 转换为 disparity 进行比较
            #     FB = 2262.0 * 0.209  # ≈ 472.758
            #     pred_disp = pred_inv_depth * FB
                
            #     print(f"\n[Debug] Image {idx}:")
            #     print(f"  GT disp range:   [{gt_disp_tensor[valid_mask].min():.2f}, {gt_disp_tensor[valid_mask].max():.2f}] px")
            #     print(f"  Pred inv_depth range: [{pred_inv_depth[valid_mask].min():.4f}, {pred_inv_depth[valid_mask].max():.4f}]")
            #     print(f"  Pred disp range: [{pred_disp[valid_mask].min():.2f}, {pred_disp[valid_mask].max():.2f}] px")
            #     print(f"  Mean/RMS Error: {mean_e:.2f} / {rms_e:.2f} px")

            
            # Instance Segmentation
            gt_inst = extract_gt_instances_fast(inst_raw.astype(np.int32), sem_train_np, gt_disp, device)
            pred_inst_list = offsets_to_instances_fast(pred_label, pred_inst[0], pred_sem_logits[0])
            
            all_gt_instances.append(gt_inst)
            all_pred_instances.append(pred_inst_list)
            
            # 定期清理 GPU 缓存
            if idx % 50 == 0:
                torch.cuda.empty_cache()

    # 计算 Instance AP
    print("\n计算 Instance AP...")
    AP, AP50, AP100m, AP50m = compute_mean_ap(all_pred_instances, all_gt_instances)

    # 输出结果
    print("\n" + "="*50)
    print("           Evaluation Results")
    print("="*50)
    print(f"\n【Semantic Segmentation】")
    print(f"  mIoU: {np.mean(miou_list)*100:.2f}%")
    print(f"\n【Depth (Disparity)】")
    print(f"  Mean Error: {np.mean(mean_err_list):.2f} px")
    print(f"  RMS Error:  {np.mean(rms_err_list):.2f} px")
    print(f"\n【Instance Segmentation】")
    print(f"  AP:     {AP*100:.2f}%")
    print(f"  AP50:   {AP50*100:.2f}%")
    print(f"  AP100m: {AP100m*100:.2f}%")
    print(f"  AP50m:  {AP50m*100:.2f}%")
    print("="*50)

    # 保存
    results = {
        "mIoU": float(np.mean(miou_list)),
        "disparity_mean_err_px": float(np.mean(mean_err_list)),  # ★ 单位: px
        "disparity_rms_err_px": float(np.mean(rms_err_list)),    # ★ 单位: px
        "AP": AP, "AP50": AP50, "AP100m": AP100m, "AP50m": AP50m
    }
    np.save("./training_logs/evaluation_results.npy", results)
    print("\n结果已保存")


if __name__ == "__main__":
    evaluate()
