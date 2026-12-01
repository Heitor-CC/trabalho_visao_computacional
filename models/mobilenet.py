"""Transfer Learning no CIFAR-10 com MobileNetV2 pré-treinada no ImageNet (Pessoa 4).

Espelha o padrão de `models/resnet.py` para manter 100% de comparabilidade com a Pessoa 3:
carrega a MobileNetV2 do torchvision (`MobileNet_V2_Weights.IMAGENET1K_V1`), substitui a
camada linear do classificador (`classifier[1]`: 1280 -> 10 classes) e aplica a estratégia
de congelamento escolhida.

Estratégias (o que é TREINADO em cada uma — total = ~2,24M parâmetros):
    "frozen"  -> apenas `classifier` (extrator de características fixo)          ~12,8 mil parâm.
    "partial" -> estágio final (`features.14`..`features.18`) + `classifier`     ~1,69 mi parâm. (~75,7%)
    "full"    -> rede inteira, partindo dos pesos do ImageNet (fine-tuning)      ~2,24 mi parâm.
    "scratch" -> rede inteira, SEM pesos pré-treinados (controle experimental)   ~2,24 mi parâm.

Decisões de projeto (equivalentes às de `models/resnet.py`):
1. `partial` descongela a partir de `features.14` (bloco com stride 2 que leva os mapas de
   8x8 para 4x4 em entradas 128x128) até `features.18` (convolução 1x1 final de 1280 canais)
   mais o classificador — proporção treinável (~75,7%) diretamente equivalente ao `layer4 + fc`
   da ResNet18 (~75,1%).
2. BatchNorm das camadas congeladas permanece em modo `eval` durante o treino
   (`freeze_bn_stats=True`), impedindo que `running_mean`/`running_var` mudem nos blocos fixos.
"""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, MobileNetV2

STRATEGIES = ("frozen", "partial", "full", "scratch")

# Em "partial", descongelamos o último estágio espacial (features.14..18) + classificador.
_PARTIAL_PREFIXES = (
    "features.14.", "features.15.", "features.16.", "features.17.", "features.18.",
    "classifier.",
)

_TRAINABLE_PREFIXES: dict[str, tuple[str, ...] | None] = {
    "frozen": ("classifier.",),
    "partial": _PARTIAL_PREFIXES,
    "full": None,
    "scratch": None,
}

# Agrupamento lógico de blocos para log/relatório (análogo a TOP_LEVEL_BLOCKS da ResNet18).
STAGE_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("stem (f0)", ("features.0.",)),
    ("stage1 (f1-3)", ("features.1.", "features.2.", "features.3.")),
    ("stage2 (f4-6)", ("features.4.", "features.5.", "features.6.")),
    ("stage3 (f7-13)", tuple(f"features.{i}." for i in range(7, 14))),
    ("stage4 (f14-18)", tuple(f"features.{i}." for i in range(14, 19))),
    ("classifier", ("classifier.",)),
]


class TransferMobileNetV2(MobileNetV2):
    """MobileNetV2 do torchvision com cabeça de `num_classes` saídas e congelamento por estratégia."""

    def __init__(
        self,
        num_classes: int = 10,
        strategy: str = "frozen",
        freeze_bn_stats: bool = True,
        pretrained: bool | None = None,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy deve ser um de {STRATEGIES}, recebido: {strategy!r}")
        super().__init__()  # arquitetura padrão MobileNetV2 (width_mult=1.0, 1000 classes)

        self.strategy = strategy
        self.freeze_bn_stats = freeze_bn_stats
        if pretrained is None:
            pretrained = strategy != "scratch"
        if pretrained:
            self.load_state_dict(MobileNet_V2_Weights.IMAGENET1K_V1.get_state_dict(progress=True))

        # Mantém Dropout(0.2) da MobileNetV2 original e adapta a Linear final para 10 classes.
        in_features = self.classifier[1].in_features
        self.classifier[1] = nn.Linear(in_features, num_classes)

        prefixes = _TRAINABLE_PREFIXES[strategy]
        for name, param in self.named_parameters():
            param.requires_grad = prefixes is None or name.startswith(prefixes)

    def train(self, mode: bool = True) -> "TransferMobileNetV2":
        super().train(mode)
        if mode and self.freeze_bn_stats:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d) and not any(
                    p.requires_grad for p in module.parameters()
                ):
                    module.eval()
        return self


def build_mobilenet_v2(
    num_classes: int = 10,
    strategy: str = "frozen",
    freeze_bn_stats: bool = True,
    pretrained: bool | None = None,
) -> nn.Module:
    """Factory usada pelos experimentos (ver `experiments/run_mobilenetv2.py`)."""
    return TransferMobileNetV2(num_classes, strategy, freeze_bn_stats, pretrained)


def describe_trainable_layers(model: nn.Module) -> dict[str, dict]:
    """Resume, por estágio lógico da MobileNetV2, quantos parâmetros são treináveis/congelados."""
    named_params = list(model.named_parameters())
    summary: dict[str, dict] = {}
    for stage_name, prefixes in STAGE_GROUPS:
        params = [p for n, p in named_params if n.startswith(prefixes)]
        total = sum(p.numel() for p in params)
        trainable = sum(p.numel() for p in params if p.requires_grad)
        status = (
            "treinável" if trainable == total
            else "congelado" if trainable == 0 else "parcial"
        )
        summary[stage_name] = {"status": status, "trainable": trainable, "total": total}
    return summary


def format_trainable_layers(summary: dict[str, dict]) -> str:
    """Formata a saída de `describe_trainable_layers` como tabela de texto para o log."""
    lines = [
        f"  {name:<16} {info['status']:<10} {info['trainable']:>10,} / {info['total']:>10,}"
        for name, info in summary.items()
    ]
    return "\n".join(["  estágio          status     treináveis /      total", *lines])
