"""Transfer Learning no CIFAR-10 com ResNet18 pré-treinada no ImageNet.

Carrega a ResNet18 do torchvision (pesos ImageNet-1k, `IMAGENET1K_V1`), troca a camada final
(1000 -> 10 classes) e aplica a estratégia de congelamento escolhida.

Estratégias (o que é TREINADO em cada uma):
    "frozen"  -> apenas `fc` (backbone = extrator de características fixo)        ~5,1 mil parâm.
    "partial" -> `layer3` + `layer4` + `fc` (dois últimos estágios residuais)   ~10,5 mi parâm.
                 (até o commit 8a322c2 era só `layer4` + `fc`, ~8,4 mi; ver config.json de cada run)
    "full"    -> rede inteira, partindo dos pesos do ImageNet (fine-tuning)     ~11,2 mi parâm.
    "scratch" -> rede inteira, SEM pesos pré-treinados (controle experimental)  ~11,2 mi parâm.

Decisões de projeto (justificadas no relatório):

1. *Stem* original mantido (conv1 7x7 stride 2 + maxpool, redução total de 4x). Com a imagem
   original de 32px, o stem deixaria mapas de 8x8 e a `layer4` terminaria em 1x1 (perda espacial
   severa). Com `img_size=128`, os mapas ficam 32x32 após o stem e 4x4 na `layer4` (64px -> 16x16
   e 2x2). Trocar o conv1 por 3x3/stride 1 (adaptação clássica para 32px) DESCARTARIA os filtros
   pré-treinados da primeira camada, enfraquecendo justamente a comparação de Transfer Learning.
   Por isso preferimos redimensionar a imagem (32 -> 128) em vez de alterar a arquitetura.

2. BatchNorm das partes congeladas fica em modo `eval` durante o treino (`freeze_bn_stats=True`).
   Congelar `requires_grad` NÃO impede o PyTorch de atualizar as estatísticas `running_mean` /
   `running_var` das camadas BN quando o modelo está em `model.train()`. Sem esse cuidado, o
   backbone "congelado" mudaria silenciosamente a cada batch. Com ele, as partes congeladas são
   de fato um extrator de características fixo (mesmo comportamento no treino e na inferência).
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights
from torchvision.models.resnet import BasicBlock, ResNet

STRATEGIES = ("frozen", "partial", "full", "scratch")

# Prefixos de parâmetros treináveis em cada estratégia (None = todos treináveis).
_TRAINABLE_PREFIXES: dict[str, tuple[str, ...] | None] = {
    "frozen": ("fc.",),
    "partial": ("layer3.", "layer4.", "fc."),
    "full": None,
    "scratch": None,
}

# Blocos de alto nível da ResNet18, na ordem do forward (usado na descrição das camadas).
TOP_LEVEL_BLOCKS = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc")


class TransferResNet18(ResNet):
    """ResNet18 do torchvision com cabeça de `num_classes` saídas e congelamento por estratégia.

    Herda de `torchvision.models.resnet.ResNet` (mesmos nomes de camadas/pesos), apenas
    sobrescreve `train()` para manter a BatchNorm das partes congeladas em modo de avaliação.
    """

    def __init__(
        self,
        num_classes: int = 10,
        strategy: str = "frozen",
        freeze_bn_stats: bool = True,
        pretrained: bool | None = None,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy deve ser um de {STRATEGIES}, recebido: {strategy!r}")
        super().__init__(BasicBlock, [2, 2, 2, 2])  # arquitetura exata da ResNet18

        self.strategy = strategy
        self.freeze_bn_stats = freeze_bn_stats
        # Por padrão, só "scratch" não usa pesos do ImageNet. `pretrained=False` permite criar
        # o modelo sem baixar pesos (ex.: para carregar um checkpoint já treinado).
        if pretrained is None:
            pretrained = strategy != "scratch"
        if pretrained:
            self.load_state_dict(ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True))

        # Nova cabeça: 512 -> num_classes (inicializada aleatoriamente; sempre treinável).
        self.fc = nn.Linear(self.fc.in_features, num_classes)

        prefixes = _TRAINABLE_PREFIXES[strategy]
        for name, param in self.named_parameters():
            param.requires_grad = prefixes is None or name.startswith(prefixes)

    def train(self, mode: bool = True) -> "TransferResNet18":
        super().train(mode)
        if mode and self.freeze_bn_stats:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d) and not any(
                        p.requires_grad for p in module.parameters()):
                    module.eval()  # não atualiza running_mean/var das camadas congeladas
        return self


def build_resnet18(
    num_classes: int = 10,
    strategy: str = "frozen",
    freeze_bn_stats: bool = True,
    pretrained: bool | None = None,
) -> nn.Module:
    """Factory usada pelos experimentos (ver `experiments/run_resnet18.py`).

    Args:
        num_classes: nº de saídas (10 no CIFAR-10).
        strategy: "frozen" | "partial" | "full" | "scratch".
        freeze_bn_stats: mantém a BN das camadas congeladas em modo eval durante o treino.
        pretrained: None = automático (ImageNet, exceto em "scratch"); False = não baixa pesos.
    """
    return TransferResNet18(num_classes, strategy, freeze_bn_stats, pretrained)


def describe_trainable_layers(model: nn.Module) -> dict[str, dict]:
    """Resume, por bloco de alto nível, quantos parâmetros são treináveis/congelados.

    Retorna, por exemplo: {"layer4": {"status": "treinável", "trainable": 8393728, "total": ...}}.
    Usado para documentar a estratégia no config.json e no log (seção Materiais e Métodos).
    """
    summary: dict[str, dict] = {}
    for block in TOP_LEVEL_BLOCKS:
        module = getattr(model, block, None)
        if module is None:
            continue
        params = list(module.parameters())
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)
        status = ("treinável" if trainable == total
                  else "congelado" if trainable == 0 else "parcial")
        summary[block] = {"status": status, "trainable": trainable, "total": total}
    return summary


def format_trainable_layers(summary: dict[str, dict]) -> str:
    """Formata a saída de `describe_trainable_layers` como texto para o log."""
    lines = [f"  {name:<7} {info['status']:<10} {info['trainable']:>11,} / {info['total']:>11,}"
             for name, info in summary.items()]
    return "\n".join(["  bloco   status       treináveis /       total", *lines])
