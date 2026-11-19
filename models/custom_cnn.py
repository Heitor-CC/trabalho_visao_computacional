"""CNN própria (Pessoas 1 e 2).

Esqueleto PARAMETRIZÁVEL para facilitar os experimentos arquiteturais exigidos pelo enunciado
(profundidade, nº de filtros, tamanho de kernel, Batch Normalization, Dropout, camadas FC).
A Pessoa 2 define o baseline oficial (valores padrão abaixo são apenas um ponto de partida).

Exemplo:
    baseline = CustomCNN()
    sem_bn   = CustomCNN(use_batchnorm=False)
    kernel5  = CustomCNN(kernel_size=5)
    mais_profunda = CustomCNN(channels=(32, 64, 128, 256))
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """[Conv -> (BN) -> ReLU] x convs_per_block -> MaxPool 2x2."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, convs_per_block: int = 2,
                 use_batchnorm: bool = True, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(convs_per_block):
            layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, kernel_size,
                                    padding=kernel_size // 2, bias=not use_batchnorm))
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """CNN própria configurável para CIFAR-10 (entrada 3x32x32 por padrão).

    Args:
        channels: nº de filtros de cada bloco convolucional (cada bloco reduz a resolução pela metade).
        kernel_size: tamanho do kernel das convoluções.
        convs_per_block: nº de convoluções por bloco.
        use_batchnorm: usa Batch Normalization após cada convolução.
        conv_dropout: Dropout2d ao final de cada bloco (0 = desativado).
        fc_hidden: neurônios das camadas totalmente conectadas ocultas (vazio = só a camada de saída).
        fc_dropout: Dropout antes de cada camada FC.
        num_classes: nº de classes de saída.
        img_size: resolução de entrada (usada para calcular a dimensão do flatten).
    """

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128), kernel_size: int = 3,
                 convs_per_block: int = 2, use_batchnorm: bool = True, conv_dropout: float = 0.0,
                 fc_hidden: tuple[int, ...] = (256,), fc_dropout: float = 0.5,
                 num_classes: int = 10, img_size: int = 32):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch, kernel_size, convs_per_block,
                                    use_batchnorm, conv_dropout))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)

        spatial = img_size // (2 ** len(channels))
        if spatial < 1:
            raise ValueError("Muitos blocos para a resolução de entrada informada.")
        fc_layers: list[nn.Module] = [nn.Flatten()]
        in_features = in_ch * spatial * spatial
        for hidden in fc_hidden:
            if fc_dropout > 0:
                fc_layers.append(nn.Dropout(fc_dropout))
            fc_layers += [nn.Linear(in_features, hidden), nn.ReLU(inplace=True)]
            in_features = hidden
        if fc_dropout > 0:
            fc_layers.append(nn.Dropout(fc_dropout))
        fc_layers.append(nn.Linear(in_features, num_classes))
        self.classifier = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

