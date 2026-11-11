import torch
from torch import nn

from .resnet import SmallResNet
from .transformer import CausalTransformer


class Classifier(nn.Module):
    def __init__(self, config, n_labels):
        super().__init__()
        self.encoder = SmallResNet(config["width"])
        self.label_embedding = nn.Embedding(n_labels, config["width"])
        self.transformer = CausalTransformer(**config)
        self.head = nn.Linear(config["width"], n_labels)
        for module in (self.label_embedding, self.transformer, self.head):
            module.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def embed(self, images, context_labels):
        if images.ndim != 5 or images.shape[1:3] != (9, 1) or context_labels.shape != images.shape[:1] + (8,):
            raise ValueError("Expected [B,9,1,H,W] images and [B,8] support labels")
        b, n, c, h, w = images.shape
        encoded = self.encoder(images.reshape(b * n, c, h, w)).reshape(b, n, -1)
        labels = self.label_embedding(context_labels)
        support = torch.stack((encoded[:, :8], labels), dim=2).flatten(1, 2)
        return torch.cat((support, encoded[:, -1:]), dim=1)

    def forward(self, images, context_labels, no_context=False):
        if no_context:
            tokens = self.encoder(images[:, -1]).unsqueeze(1)
        else:
            tokens = self.embed(images, context_labels)
        return self.head(self.transformer(tokens, query_only=no_context)[:, -1])
