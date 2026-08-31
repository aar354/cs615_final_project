import torch
from torch import nn
from torch.nn import functional as F

class DoubleConv(nn.Module):

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Encoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.block1 = DoubleConv(3, 32)
        self.block2 = DoubleConv(32, 64)
        self.block3 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor):
        skip1 = self.block1(x)                 # B × 32 × 256 × 256
        skip2 = self.block2(self.pool(skip1))  # B × 64 × 128 × 128
        skip3 = self.block3(self.pool(skip2))  # B × 128 × 64 × 64
        bottleneck_input = self.pool(skip3)    # B × 128 × 32 × 32
        return bottleneck_input, (skip1, skip2, skip3)


class UpBlock(nn.Module):

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.reduce_channels = nn.Conv2d(in_channels, out_channels, 1)
        self.combine = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce_channels(x)
        return self.combine(torch.cat((x, skip), dim=1))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 32, 32)

    def forward(self, x: torch.Tensor, skips: tuple[torch.Tensor, ...]) -> torch.Tensor:
        skip1, skip2, skip3 = skips
        x = self.up3(x, skip3)
        x = self.up2(x, skip2)
        return self.up1(x, skip1)


class UNet(nn.Module):

    def __init__(self, num_classes: int = 13):
        super().__init__()
        self.encoder = Encoder()
        self.bottleneck = DoubleConv(128, 256)
        self.decoder = Decoder()
        self.classifier = nn.Conv2d(32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x, skips)
        return self.classifier(x)


class ClassInteractionHead(nn.Module):

    def __init__(self, channels: int, num_classes: int, relation_dim: int = 32):
        super().__init__()
        self.num_classes = num_classes
        self.classifier = nn.Conv2d(channels, num_classes, 1)
        pair_channels = 4 * channels
        self.relation = nn.Sequential(
            nn.Linear(pair_channels, relation_dim),
            nn.ReLU(inplace=True),
            nn.Linear(relation_dim, 1),
        )
        self.message = nn.Linear(channels, channels, bias=False)
        self.norm = nn.LayerNorm(channels)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        self.refinement_scale = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = features.shape
        pixels = features.flatten(2).transpose(1, 2)  # B x N x D
        probabilities = self.classifier(features).softmax(dim=1)
        weights = probabilities.flatten(2)  # B x C x N

        # Each token is the probability-weighted mean feature of one class.
        tokens = torch.bmm(weights, pixels)
        tokens = tokens / weights.sum(dim=2, keepdim=True).clamp_min(1e-6)

        receiver = tokens.unsqueeze(2).expand(-1, -1, self.num_classes, -1)
        sender = tokens.unsqueeze(1).expand(-1, self.num_classes, -1, -1)
        pairs = torch.cat(
            (receiver, sender, receiver - sender, receiver * sender), dim=-1
        )
        relations = torch.sigmoid(self.relation(pairs)).squeeze(-1)

        messages = torch.bmm(relations, self.message(tokens))
        messages = messages / relations.sum(dim=2, keepdim=True).clamp_min(1e-6)
        refined_tokens = self.norm(tokens + messages)

        context = torch.bmm(weights.transpose(1, 2), refined_tokens)
        context = context.transpose(1, 2).reshape(batch, channels, height, width)
        refined = features + self.refinement_scale * self.project(context)
        return self.classifier(refined)


class ClassInteractionUNet(nn.Module):

    def __init__(self, num_classes: int = 13, relation_dim: int = 32):
        super().__init__()
        self.encoder = Encoder()
        self.bottleneck = DoubleConv(128, 256)
        self.decoder = Decoder()
        self.interaction = ClassInteractionHead(32, num_classes, relation_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x, skips)
        return self.interaction(x)


def build_model(config: dict) -> nn.Module:

    model_name = config.get("model_name", "unet")
    if model_name == "unet":
        return UNet(config["num_classes"])
    if model_name == "class_interaction_unet":
        return ClassInteractionUNet(
            config["num_classes"], config.get("relation_dim", 32)
        )
    raise ValueError(f"Unknown model_name: {model_name!r}")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
