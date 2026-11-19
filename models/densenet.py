"""Transfer Learning — arquitetura 2: DenseNet121 (Pessoa 4).

PLACEHOLDER funcional: carrega a DenseNet121 do torchvision com pesos do ImageNet, troca o
classificador para 10 classes e aplica a estratégia de congelamento escolhida.
A Pessoa 4 pode trocar para MobileNetV2/EfficientNet mantendo a mesma interface.

Estratégias:
    "frozen"  -> backbone congelado; treina apenas o classificador
    "partial" -> descongela o último bloco denso (denseblock4 + norm5) + classificador
    "full"    -> fine-tuning da rede completa
    "scratch" -> mesma arquitetura, SEM pesos pré-treinados (treino do zero)

Lembrete: use config["normalization"] = "imagenet" e img_size 64/128/224 nos experimentos.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

STRATEGIES = ("frozen", "partial", "full", "scratch")


def build_densenet121(num_classes: int = 10, strategy: str = "frozen") -> nn.Module:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy deve ser um de {STRATEGIES}")
    weights = None if strategy == "scratch" else models.DenseNet121_Weights.IMAGENET1K_V1
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    if strategy in ("frozen", "partial"):
        unfrozen = ("classifier.",)
        if strategy == "partial":
            unfrozen += ("features.denseblock4.", "features.norm5.")
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(unfrozen)
    return model

