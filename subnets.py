import torch
import torch.nn as nn
from layers import FFTProcessor, DynamicConv1d, ChannelAttention


class SingleBranchExtractor(nn.Module):


    def __init__(self, use_fft=True):
        super().__init__()
        self.use_fft = use_fft

        if use_fft:
            self.fft = FFTProcessor(cut_rate=0.1)

        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU()
        )

        self.layer1 = nn.Sequential(
            DynamicConv1d(16, 64, kernel_size=3),
            nn.BatchNorm1d(64),
            ChannelAttention(64, reduction=16),
            nn.ReLU()
        )

        self.layer2 = nn.Sequential(
            DynamicConv1d(64, 128, kernel_size=3),
            nn.BatchNorm1d(128),
            ChannelAttention(128, reduction=16),
            nn.ReLU()
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)

        if self.use_fft:
            x = self.fft(x)

        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)


        x = self.global_pool(x).flatten(1)
        return x


class DynamicFusionModule(nn.Module):


    def __init__(self, feature_dim=128):
        super().__init__()

        self.attention_net = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x_raman, x_ir):

        cat_feat = torch.cat((x_raman, x_ir), dim=1)
        alpha = self.attention_net(cat_feat)
        fused = alpha * x_raman + (1 - alpha) * x_ir
        return fused