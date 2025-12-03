# dataset/cityscapes.py
import os
import cv2
import torch
import numpy as np
import random
from torch.utils.data import Dataset

class CityscapesMTL(Dataset):
    """
    Cityscapes multi-task dataset for:
      - semantic segmentation (trainId labels 0..18, ignore=255)
      - instance offset regression (2 channels: dx, dy) normalized to [-1, 1]
      - metric inverse depth (1 channel): inv_depth = disparity / (f * B), unit: 1/m
    Returns per item:
      img:   torch.FloatTensor (3, H, W), range [0,1]
      sem:   torch.LongTensor (H, W), values 0..18 or 255 (ignore)
      offsets: torch.FloatTensor (2, H, W), (dx, dy) normalized to [-1, 1] (0 for background/ignore)
      depth: torch.FloatTensor (1, H, W), metric inverse depth (1/m), 0 for invalid/sky
    Notes:
      - disparity reading expects Cityscapes SGM format (stored scaled by 256; 0 for invalid)
      - We follow paper appendix: use inverse depth (can represent infinite distance).
      - Offsets are normalized by image dimensions for stable training.
    """
    def __init__(self, root, split="train", transform=None, resize=None, return_raw=False):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform
        self.resize = resize  # tuple (W, H) or None
        self.return_raw = return_raw  # 是否返回原始数据（用于评估）

        # ---------------------------
        # Cityscapes id->trainId 映射表 (根据 Cityscapes 官方 trainId)
        # 255 为 ignore index
        # ---------------------------
        id_to_trainid = {
            0: 255,  1: 255,  2: 255,  3: 255,  4: 255,  5: 255,  6: 255,
            7: 0,    8: 1,    9: 255,  10: 255, 11: 2,   12: 3,   13: 4,
            14: 255, 15: 255, 16: 255, 17: 5,   18: 255, 19: 6,   20: 7,
            21: 8,   22: 9,   23: 10,  24: 11,  25: 12,  26: 13,  27: 14,
            28: 15,  29: 255, 30: 255, 31: 16,  32: 17,  33: 18,  -1: 255
        }
        # create full 0..255 lookup table (uint8)
        self.id_to_trainid_map = np.ones(256, dtype=np.uint8) * 255
        for k, v in id_to_trainid.items():
            if 0 <= k < 256:
                self.id_to_trainid_map[k] = v

        # ---------------------------
        # collect image paths
        # ---------------------------
        img_dir = os.path.join(root, "leftImg8bit", split)
        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"Cityscapes image directory not found: {img_dir}")

        self.img_paths = []
        for city in sorted(os.listdir(img_dir)):
            city_path = os.path.join(img_dir, city)
            if not os.path.isdir(city_path):
                continue
            for name in sorted(os.listdir(city_path)):
                if name.endswith("_leftImg8bit.png"):
                    self.img_paths.append(os.path.join(city_path, name))

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 语义标签
        sem_path = img_path.replace(os.path.join("leftImg8bit", self.split),
                                    os.path.join("gtFine", self.split)).replace("_leftImg8bit.png", "_gtFine_labelIds.png")
        sem_raw = cv2.imread(sem_path, cv2.IMREAD_UNCHANGED).astype(np.int32)
        sem_train = self.id_to_trainid_map[np.clip(sem_raw, 0, 255).astype(np.uint8)]

        # 实例 offset
        inst_path = img_path.replace(os.path.join("leftImg8bit", self.split),
                                    os.path.join("gtFine", self.split)).replace("_leftImg8bit.png", "_gtFine_instanceIds.png")
        inst_raw = cv2.imread(inst_path, cv2.IMREAD_UNCHANGED).astype(np.int32)
        offsets = self._compute_instance_offset_map(inst_raw)

        # 深度
        disp_path = img_path.replace(os.path.join("leftImg8bit", self.split),
                                    os.path.join("disparity", self.split)).replace("_leftImg8bit.png", "_disparity.png")
        disp_raw = cv2.imread(disp_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        disp = disp_raw / 256.0
        
        # ★ modified for metric inverse depth
        # Cityscapes 相机参数: f=2262 px, B=0.209 m
        # metric inverse depth = disparity / (f * B) = disparity / fB, 单位: 1/m
        # 这样 depth(m) = 1 / inv_depth = fB / disparity
        f = 2262.0   # focal length in pixels
        B = 0.209    # baseline in meters
        fB = f * B   # ≈ 472.758
        
        inv_depth = np.zeros_like(disp)
        valid = disp > 0
        inv_depth[valid] = disp[valid] / fB  # ★ metric inverse depth (1/m)
        inv_depth[sem_train == 10] = 0.0  # 对天空像素置零

        # ===============================
        # Data Augmentation （论文A.1节）
        # ===============================
        if self.split == 'train':
            # 1. 随机水平翻转
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
                sem_train = np.fliplr(sem_train).copy()
                offsets[0] = -np.fliplr(offsets[0])
                offsets[1] = np.fliplr(offsets[1])
                inv_depth = np.fliplr(inv_depth).copy()

            # 2. 随机缩放 (0.7~2.0)
            scale = random.uniform(0.7, 2.0)
            H, W = img.shape[:2]
            new_W, new_H = int(W * scale), int(H * scale)
            img = cv2.resize(img, (new_W, new_H), interpolation=cv2.INTER_LINEAR)
            sem_train = cv2.resize(sem_train, (new_W, new_H), interpolation=cv2.INTER_NEAREST)
            # offsets 已经归一化，resize 时不需要乘以 scale
            offsets = np.stack([
                cv2.resize(offsets[0], (new_W, new_H), interpolation=cv2.INTER_LINEAR),
                cv2.resize(offsets[1], (new_W, new_H), interpolation=cv2.INTER_LINEAR)
            ], axis=0)
            inv_depth = cv2.resize(inv_depth, (new_W, new_H), interpolation=cv2.INTER_LINEAR)

            # 3. 随机裁剪 512×512
            crop_h, crop_w = 512, 512
            if new_H > crop_h and new_W > crop_w:
                y1 = random.randint(0, new_H - crop_h)
                x1 = random.randint(0, new_W - crop_w)
                img = img[y1:y1+crop_h, x1:x1+crop_w]
                sem_train = sem_train[y1:y1+crop_h, x1:x1+crop_w]
                offsets = offsets[:, y1:y1+crop_h, x1:x1+crop_w]
                inv_depth = inv_depth[y1:y1+crop_h, x1:x1+crop_w]

        # ===============================
        # 转换为 Tensor
        # ===============================
        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        sem_t = torch.from_numpy(sem_train).long()
        offsets_t = torch.from_numpy(offsets).float()
        depth_t = torch.from_numpy(inv_depth).float().unsqueeze(0)

        # 如果需要返回原始数据（用于评估）
        if self.return_raw:
            raw_data = {
                'disp_raw': disp,  # 原始 disparity (float32, 未转换为 inverse depth)
                'inst_raw': inst_raw,  # 原始 instance IDs (int32)
                'sem_raw': sem_raw,  # 原始 semantic labels (int32)
            }
            return img_t, sem_t, offsets_t, depth_t, raw_data
        else:
            return img_t, sem_t, offsets_t, depth_t

    def _compute_instance_offset_map(self, inst_ids):
        """
        Compute per-pixel offset to instance centroid (normalized to [-1, 1]).
        inst_ids: numpy (H,W) of instance ids (encoded values)
        Returns:
            offsets: ndarray (2, H, W) float32, offsets[0]=dx, offsets[1]=dy (normalized)
        Notes:
            - treat inst_id == 0 or inst_id == 255 as background/ignore -> offsets 0
            - offsets are normalized by image dimensions: dx/W*2, dy/H*2 to range [-1, 1]
            - this implementation loops over unique instance ids (reasonable for Cityscapes)
        """
        H, W = inst_ids.shape
        offsets = np.zeros((2, H, W), dtype=np.float32)

        unique_ids = np.unique(inst_ids)
        # exclude background (0) and ignore (255)
        for uid in unique_ids:
            if uid == 0 or uid == 255:
                continue
            mask = (inst_ids == uid)
            if mask.sum() == 0:
                continue
            ys, xs = np.nonzero(mask)
            # centroid (float)
            cx = xs.mean()
            cy = ys.mean()
            # dx = center_x - x, dy = center_y - y (normalized to [-1, 1])
            offsets[0][mask] = ((cx - xs) / W * 2.0).astype(np.float32)
            offsets[1][mask] = ((cy - ys) / H * 2.0).astype(np.float32)

        return offsets
