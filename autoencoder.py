import torch
import torch.nn as nn
from icecream import ic


class Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(channels[0], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.network(x)
        x_pooled = self.pool(x)
        return x, x_pooled


class Decoder(nn.Module):
    def __init__(self, channels):
        """
        channels[0]: input channels (from previous decoder/bottleneck)
        channels[1]: output channels
        After upsampling + skip concat: channels[0] + channels[0] = 2*channels[0] fed into network
        """
        super().__init__()

        self.transp = nn.ConvTranspose2d(channels[0], channels[0], kernel_size=2, stride=2)

        # After concat with skip connection: channels[0] (upsampled) + channels[0] (skip) = 2*channels[0]
        self.network = nn.Sequential(
            nn.Conv2d(channels[0] * 2, channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels[1], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.transp(x)

        # Handle potential size mismatch due to odd input dimensions
        if x.shape != skip.shape:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)

        x = torch.cat([x, skip], dim=1)
        x = self.network(x)
        return x


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder path
        self.encoder1 = Encoder([3,    64])
        self.encoder2 = Encoder([64,   128])
        self.encoder3 = Encoder([128,  256])
        self.encoder4 = Encoder([256,  512])
        self.encoder5 = Encoder([512,  1024])

        # Decoder path — each decoder upsamples and merges with its paired skip
        # transp: channels[0] -> channels[0], then cat with skip (same size), so 2*channels[0] -> channels[1]
        self.decoder1 = Decoder([1024, 512])
        self.decoder2 = Decoder([512,  256])
        self.decoder3 = Decoder([256,  128])
        self.decoder4 = Decoder([128,  64])
        self.decoder5 = Decoder([64,   32])

        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        # Encoder — save skip connections
        s1, x1 = self.encoder1(x)   # s1: (B, 64,   H,    W)
        s2, x2 = self.encoder2(x1)  # s2: (B, 128,  H/2,  W/2)
        s3, x3 = self.encoder3(x2)  # s3: (B, 256,  H/4,  W/4)
        s4, x4 = self.encoder4(x3)  # s4: (B, 512,  H/8,  W/8)
        s5, x5 = self.encoder5(x4)  # s5: (B, 1024, H/16, W/16)

        ic(s1.shape, s2.shape, s3.shape, s4.shape, s5.shape)
        ic(x5.shape)

        # Decoder — each step upsamples and merges with paired skip
        d1 = self.decoder1(x5, s5)  # (B, 512,  H/16, W/16)
        d2 = self.decoder2(d1, s4)  # (B, 256,  H/8,  W/8)
        d3 = self.decoder3(d2, s3)  # (B, 128,  H/4,  W/4)
        d4 = self.decoder4(d3, s2)  # (B, 64,   H/2,  W/2)
        d5 = self.decoder5(d4, s1)  # (B, 32,   H,    W)

        ic(d1.shape, d2.shape, d3.shape, d4.shape, d5.shape)

        out = self.final(d5)         # (B, 1, H, W)
        ic(out.shape)

        return out


if __name__ == "__main__":
    model = AutoEncoder()

    import numpy as np
    image = np.random.random((3, 640, 480))
    image = torch.from_numpy(image).float().unsqueeze(0)

    # out = model(image)
    # print(f"\nInput shape:  {image.shape}")
    # print(f"Output shape: {out.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params:,}")