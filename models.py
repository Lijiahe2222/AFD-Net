import torch
import torch.nn as nn
from subnets import SingleBranchExtractor, DynamicFusionModule


class AFDNet(nn.Module):
    """
    AFD-Net
    """

    def __init__(self, num_classes=5):
        super().__init__()


        self.raman_branch = SingleBranchExtractor(use_fft=True)
        self.ir_branch = SingleBranchExtractor(use_fft=True)


        self.fusion = DynamicFusionModule(feature_dim=128)


        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, num_classes)
        )

    def forward(self, x_ir, x_raman):
        feat_ir = self.ir_branch(x_ir)  # (B, 128)
        feat_raman = self.raman_branch(x_raman)  # (B, 128)

        feat_fused = self.fusion(feat_raman, feat_ir)  # (B, 128)
        logits = self.classifier(feat_fused)
        return logits