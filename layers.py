import torch
import torch.nn as nn
import torch.fft


# ==============================================================================
class FFTProcessor(nn.Module):
    """

    """

    def __init__(self, cut_rate=0.1):
        super().__init__()
        self.cut_rate = cut_rate

        self.fusion_conv = nn.Conv1d(2, 1, kernel_size=1)
        self.bn = nn.BatchNorm1d(1)
        self.relu = nn.ReLU()

    def forward(self, x):
        # x shape: (B, 1, L)
        x_squeeze = x.squeeze(1)  # (B, L)


        fft_out = torch.fft.rfft(x_squeeze, dim=-1)


        L_fft = fft_out.shape[-1]
        keep_n = int(L_fft * (1 - self.cut_rate))
        fft_out = fft_out[:, :keep_n]


        spectral_feature = torch.stack([fft_out.real, fft_out.imag], dim=1)

        out = self.fusion_conv(spectral_feature)  # (B, 1, L_keep)
        out = self.relu(self.bn(out))
        return out


class DynamicConv1d(nn.Module):
    """

    """

    def __init__(self, in_channels, out_channels, kernel_size, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.kernel_size = kernel_size


        reduced_dim = max(in_channels // reduction, 1)
        self.attention = nn.Sequential(
            nn.Linear(in_channels, reduced_dim),
            nn.ReLU(),
            nn.Linear(reduced_dim, out_channels * in_channels * kernel_size),
        )

    def forward(self, x):
        b, c, l = x.size()

        # 1.
        pool = self.avg_pool(x).view(b, c)
        weights = self.attention(pool)
        weights = weights.view(b, self.out_channels, self.in_channels, self.kernel_size)

        # 2.
        x_reshape = x.view(1, b * c, l)
        weights_reshape = weights.view(b * self.out_channels, self.in_channels, self.kernel_size)

        out = nn.functional.conv1d(
            x_reshape, weights_reshape,
            padding=self.kernel_size // 2,
            groups=b
        )
        return out.view(b, self.out_channels, l)


class ChannelAttention(nn.Module):


    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # MLP
        self.fc = nn.Sequential(
            nn.Linear(channel, max(channel // reduction, 1), bias=False),
            nn.ReLU(),
            nn.Linear(max(channel // reduction, 1), channel, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        weight = self.sigmoid(avg_out + max_out).view(b, c, 1)
        return x * weight