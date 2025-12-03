# models/mtl_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_resnet101

# class MTLDeepLab(nn.Module):
#     """
#     Multi-task DeepLab (shared backbone + 3 decoders)
#     Architecture follows Kendall et al. Appendix A:
#       - Encoder: ResNet101 + ASPP (as in DeepLabv3)
#       - Shared representation -> per-task decoders.
#       - Each decoder: 3x3 conv (256) -> 1x1 conv (256) + BN + ReLU -> 1x1 conv (out_channels)
#       - No activation on semantic logits (cross-entropy will be applied externally).
#       - Instance head: regress 2 channels (dx, dy) in pixel units (no Tanh).
#       - Depth head: regress 1 channel (inverse depth in metric units), no Sigmoid here.
#       - Add learnable task log-variances (s = log sigma^2) to support the paper's uncertainty loss.
#     """
#     def __init__(self, num_classes=19, pretrained=True):
#         super().__init__()

#         # load torchvision DeepLabv3-ResNet101 backbone + ASPP
#         base = deeplabv3_resnet101(pretrained=pretrained, progress=True)
#         # backbone returns dict-like features
#         self.backbone = base.backbone

#         classifier = getattr(base, "classifier", None)
#         if classifier is None:
#             raise RuntimeError("deeplabv3_resnet101 classifier not found in torchvision model")
#         # ASPP module (the first submodule of classifier in torchvision)
#         self.aspp = classifier[0]

#         # after self.aspp is loaded
#         for m in self.aspp.modules():
#             if isinstance(m, nn.BatchNorm2d):
#                 m.eval()  # use running_mean/var instead of batch statistics

#         # ASPP usually projects to 256 channels (paper / torchvision)
#         aspp_out_ch = 256  # keep this constant (paper uses 256)

#         # Build decoders exactly as described in Appendix A:
#         # 3x3 conv -> 1x1 conv (256) + BN + ReLU -> 1x1 conv (out)
#         def make_decoder(out_channels):
#             return nn.Sequential(
#                 nn.Conv2d(aspp_out_ch, 256, kernel_size=3, padding=1, bias=False),
#                 nn.BatchNorm2d(256),
#                 nn.ReLU(inplace=True),
#                 nn.Conv2d(256, 256, kernel_size=1, bias=False),
#                 nn.BatchNorm2d(256),
#                 nn.ReLU(inplace=True),
#                 nn.Conv2d(256, out_channels, kernel_size=1)
#             )

#         # semantic head: outputs logits for num_classes (no softmax here)
#         self.sem_head = make_decoder(num_classes)

#         # instance head: outputs 2 channels (dx, dy), raw pixel offsets (no Tanh)
#         self.inst_head = make_decoder(2)

#         # depth head: outputs 1 channel (inverse depth, raw regression)
#         self.depth_head = make_decoder(1)


#     def forward(self, x):
#         # x: [N,3,H,W]
#         feats = self.backbone(x)['out']   # feature map from backbone + dilations
#         feats = self.aspp(feats)          # ASPP -> typically [N, 256, h, w]

#         # Upsample ASPP features to input resolution so decoders operate at label resolution.
#         # (Paper applies bilinear upsampling to bring outputs to input resolution)
#         feats_upsampled = F.interpolate(feats, size=x.shape[-2:], mode='bilinear', align_corners=False)

#         sem_logits = self.sem_head(feats_upsampled)    # [N, num_classes, H, W]
#         inst_map = self.inst_head(feats_upsampled)     # [N, 2, H, W] (dx, dy in pixels)
#         depth_map = self.depth_head(feats_upsampled)   # [N, 1, H, W] (inverse depth, raw)

#         # return predictions plus log-variances so training loop can construct the uncertainty weighted loss
#         # Many training scripts prefer to keep log_vars inside model (so they get optimized together).
#         return sem_logits, inst_map, depth_map

class MTLDeepLab(nn.Module):
    """
    Multi-task DeepLab (shared backbone + 3 decoders)
    Architecture follows Kendall et al. Appendix A:
      - Encoder: ResNet101 + ASPP (as in DeepLabv3)
      - Shared representation -> per-task decoders.
      - Each decoder: 3x3 conv (256) -> 1x1 conv (256) + BN + ReLU -> 1x1 conv (out_channels)
      - No activation on semantic logits (cross-entropy will be applied externally).
      - Instance head: regress 2 channels (dx, dy) in pixel units (no Tanh).
      - Depth head: regress 1 channel (inverse depth in metric units), no Sigmoid here.
      - Add learnable task log-variances (s = log sigma^2) to support the paper's uncertainty loss.
    """
    def __init__(self, num_classes=19, pretrained=True):
        super().__init__()

        # load torchvision DeepLabv3-ResNet101 backbone + ASPP
        base = deeplabv3_resnet101(pretrained=pretrained, progress=True)
        # backbone returns dict-like features
        self.backbone = base.backbone

        classifier = getattr(base, "classifier", None)
        if classifier is None:
            raise RuntimeError("deeplabv3_resnet101 classifier not found in torchvision model")
        # ASPP module (the first submodule of classifier in torchvision)
        self.aspp = classifier[0]

        # after self.aspp is loaded
        for m in self.aspp.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()  # use running_mean/var instead of batch statistics

        # ASPP usually projects to 256 channels (paper / torchvision)
        aspp_out_ch = 256  # keep this constant (paper uses 256)

        # Build decoders exactly as described in Appendix A:
        # 3x3 conv -> 1x1 conv (256) + BN + ReLU -> 1x1 conv (out)
        def make_decoder(out_channels):
            return nn.Sequential(
                nn.Conv2d(aspp_out_ch, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, out_channels, kernel_size=1)
            )

        # semantic head: outputs logits for num_classes (no softmax here)
        self.sem_head = make_decoder(num_classes)

        # instance head: outputs 2 channels (dx, dy), raw pixel offsets (no Tanh)
        self.inst_head = make_decoder(2)

        # depth head: outputs 1 channel (inverse depth, raw regression)
        self.depth_head = make_decoder(1)

        # ★ 兼容旧模型：添加 log_vars 占位符（不参与训练）
        # 如果加载的旧权重包含 log_vars，会被自动加载
        # 如果是新训练，这个值不会被使用
        self.log_vars = nn.Parameter(torch.zeros(3), requires_grad=False)


    def forward(self, x):
        # x: [N,3,H,W]
        feats = self.backbone(x)['out']   # feature map from backbone + dilations
        feats = self.aspp(feats)          # ASPP -> typically [N, 256, h, w]

        # Upsample ASPP features to input resolution so decoders operate at label resolution.
        # (Paper applies bilinear upsampling to bring outputs to input resolution)
        feats_upsampled = F.interpolate(feats, size=x.shape[-2:], mode='bilinear', align_corners=False)

        sem_logits = self.sem_head(feats_upsampled)    # [N, num_classes, H, W]
        inst_map = self.inst_head(feats_upsampled)     # [N, 2, H, W] (dx, dy in pixels)
        depth_map = self.depth_head(feats_upsampled)   # [N, 1, H, W] (inverse depth, raw)

        # ★ 根据训练/评估模式返回不同数量的值
        # 训练时(training=True)：只返回3个值，log_vars在外部的AutomaticWeightedLoss中
        # 评估时(training=False)：返回4个值，兼容旧模型的接口
        if self.training:
            return sem_logits, inst_map, depth_map
        else:
            return sem_logits, inst_map, depth_map, self.log_vars