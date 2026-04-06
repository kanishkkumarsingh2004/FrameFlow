import torch.nn as nn


class Encoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU()
        )

        # compress spatial dimension
        self.pool = nn.AdaptiveAvgPool2d((4,4))

    def forward(self,x):

        x = self.conv(x)

        x = self.pool(x)

        return x


class Decoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.deconv = nn.Sequential(
            # Start from 4x4
            nn.ConvTranspose2d(128, 64, 4, 2, 1), # 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),  # 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(16, 8, 4, 2, 1),   # 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(8, 4, 4, 2, 1),    # 128x128
            nn.ReLU(),
            nn.ConvTranspose2d(4, 2, 4, 2, 1),    # 256x256
            nn.ReLU(),
            nn.ConvTranspose2d(2, 3, 4, 2, 1),    # 512x512
            nn.Sigmoid()
        )

    def forward(self,x):

        return self.deconv(x)


class Model(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = Encoder()

        # feature size = 128*4*4 = 2048
        self.temporal = nn.LSTM(
            input_size=2048,
            hidden_size=512,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(512,2048)

        self.decoder = Decoder()


    def forward(self,x):

        batch = x.shape[0]

        feat = self.encoder(x)

        feat = feat.view(batch,1,-1)

        out,_ = self.temporal(feat)

        out = out[:,-1]

        out = self.fc(out)

        out = out.view(batch,128,4,4)

        frame = self.decoder(out)

        return frame