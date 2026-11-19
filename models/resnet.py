"""Transfer Learning — arquitetura 1: ResNet18 (Pessoa 3).

PLACEHOLDER funcional: carrega a ResNet18 do torchvision com pesos do ImageNet, troca a
camada final para 10 classes e aplica a estratégia de congelamento escolhida.
A Pessoa 3 é responsável por ajustar/validar as estratégias e documentá-las no relatório.

Estratégias:
    "frozen"  -> backbone congelado; treina apenas a camada FC (classificador)
    "partial" -> descongela o último estágio (layer4) + FC
    "full"    -> fine-tuning da rede completa
    "scratch" -> mesma arquitetura, SEM pesos pré-treinados (treino do zero)

Lembrete: use config["normalization"] = "imagenet" e img_size 64/128/224 nos experimentos.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

STRATEGIES = ("frozen", "partial", "full", "scratch")


def build_resnet18(num_classes: int = 10, strategy: str = "frozen") -> nn.Module:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy deve ser um de {STRATEGIES}")
    weights = None if strategy == "scratch" else models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if strategy in ("frozen", "partial"):
        for name, param in model.named_parameters():
            trainable = name.startswith("fc.") or (strategy == "partial" and name.startswith("layer4."))
            param.requires_grad = trainable
    return model


# TODO (Pessoa 3): avaliar se, para img_size pequeno (32/64), vale adaptar o stem
# (conv1 3x3 stride 1 e remover o maxpool) — e justificar no relatório.

