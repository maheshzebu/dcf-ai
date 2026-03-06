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
        # the input is concatinated, the current search region and the target patch
        self.encoder1 = Encoder([6,   64])
        self.encoder2 = Encoder([64,  128])
        self.encoder3 = Encoder([128, 256])

        # Decoder path
        self.decoder3 = Decoder([256, 128])
        self.decoder4 = Decoder([128, 64])
        self.decoder5 = Decoder([64,  32])

        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        s1, x1 = self.encoder1(x)   # (B,64,H,W)
        s2, x2 = self.encoder2(x1)  # (B,128,H/2,W/2)
        s3, x3 = self.encoder3(x2)  # (B,256,H/4,W/4)

        # Decoder
        d3 = self.decoder3(x3, s3)  # (B,128,H/4,W/4)
        d4 = self.decoder4(d3, s2)  # (B,64,H/2,W/2)
        d5 = self.decoder5(d4, s1)  # (B,32,H,W)

        # ic(d3.shape, d4.shape, d5.shape)

        out = self.final(d5)
        # ic(out.shape)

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