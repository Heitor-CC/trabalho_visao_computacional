"""CNN própria configurável (Pessoas 1 e 2).

Recebe os parâmetros arquiteturais via argumentos ou dicionário de configuração
(`CustomCNN.from_config(...)`) e expõe `get_architecture_config()`, que o
`src.engine.run_experiment()` grava automaticamente em `config.json` para o relatório.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "leaky_relu": lambda: nn.LeakyReLU(0.1, inplace=True),
    "gelu": nn.GELU,
    "elu": lambda: nn.ELU(inplace=True),
}

POOLING_LAYERS = {
    "max": ("MaxPool2d(kernel_size=2)", lambda: nn.MaxPool2d(kernel_size=2, stride=2)),
    "avg": ("AvgPool2d(kernel_size=2)", lambda: nn.AvgPool2d(kernel_size=2, stride=2)),
}


def _to_int_tuple(value: int | Sequence[int] | None) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, int):
        return (value,)
    return tuple(int(v) for v in value)


class ConvBlock(nn.Module):
    """Bloco modular: [Conv -> BN -> Act -> Dropout2d] x convs_per_block -> Pool"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        convs_per_block: int = 2,
        use_batchnorm: bool = True,
        activation: str = "relu",
        pooling: str = "max",
        conv_dropout: float = 0.0,
    ):
        super().__init__()
        layers = []
        act_fn = ACTIVATIONS[activation]
        _, pool_fn = POOLING_LAYERS[pooling]

        for i in range(convs_per_block):
            layers.append(
                nn.Conv2d(
                    in_channels=in_ch if i == 0 else out_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=not use_batchnorm,
                )
            )
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(act_fn())
            if conv_dropout > 0:
                layers.append(nn.Dropout2d(conv_dropout))

        layers.append(pool_fn())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    def __init__(
        self,
        filters: Sequence[int] = (32, 64, 128),
        kernel_size: int | Sequence[int] = 3,
        convs_per_block: int = 2,
        activation: str = "relu",
        pooling: str = "max",
        use_batchnorm: bool = True,
        fc_neurons: int | Sequence[int] | None = (256,),
        dropout_rate: float = 0.5,
        conv_dropout: float = 0.0,
        num_classes: int = 10,
        img_size: int = 32,
        *,
        channels: Sequence[int] | None = None,
        fc_hidden: int | Sequence[int] | None = None,
        fc_dropout: float | None = None,
    ):
        super().__init__()
        activation = activation.lower()
        pooling = pooling.lower()
        filters_tuple = _to_int_tuple(channels if channels is not None else filters)
        fc_tuple = _to_int_tuple(fc_hidden if fc_hidden is not None else fc_neurons)
        dropout_rate = float(fc_dropout if fc_dropout is not None else dropout_rate)
        conv_dropout = float(conv_dropout)

        # Permite kernel_size único (ex: 3) ou lista por bloco (ex: [5, 3, 3])
        if isinstance(kernel_size, int):
            block_kernels = [kernel_size] * len(filters_tuple)
        else:
            block_kernels = [int(k) for k in kernel_size]
            if len(block_kernels) != len(filters_tuple):
                raise ValueError("kernel_size como lista deve ter o mesmo tamanho de filters.")

        if activation not in ACTIVATIONS:
            raise ValueError(f"Ativação inválida: {activation}. Opções: {list(ACTIVATIONS)}")
        if pooling not in POOLING_LAYERS:
            raise ValueError(f"Pooling inválido: {pooling}. Opções: {list(POOLING_LAYERS)}")

        # Salva especificação para o relatório automático (get_architecture_config)
        self._arch_spec = {
            "filters": list(filters_tuple),
            "block_kernels": block_kernels,
            "kernel_size": kernel_size if isinstance(kernel_size, int) else list(block_kernels),
            "convs_per_block": convs_per_block,
            "activation": activation,
            "pooling": pooling,
            "use_batchnorm": use_batchnorm,
            "fc_neurons": list(fc_tuple),
            "dropout_rate": dropout_rate,
            "conv_dropout": conv_dropout,
            "num_classes": num_classes,
            "img_size": img_size,
        }

        # 1. Extrator de Características
        blocks = []
        in_ch = 3
        for out_ch, k_size in zip(filters_tuple, block_kernels):
            blocks.append(
                ConvBlock(
                    in_ch=in_ch,
                    out_ch=out_ch,
                    kernel_size=k_size,
                    convs_per_block=convs_per_block,
                    use_batchnorm=use_batchnorm,
                    activation=activation,
                    pooling=pooling,
                    conv_dropout=conv_dropout,
                )
            )
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)

        # 2. Resolução espacial restante após os subamostramentos
        spatial = img_size // (2 ** len(filters_tuple))
        if spatial < 1:
            raise ValueError(
                f"img_size={img_size} é muito pequeno para {len(filters_tuple)} blocos de pooling."
            )
        in_features = in_ch * spatial * spatial

        # 3. Classificador (Fully Connected Layers)
        act_fn = ACTIVATIONS[activation]
        fc_layers: list[nn.Module] = [nn.Flatten()]
        for hidden in fc_tuple:
            if dropout_rate > 0:
                fc_layers.append(nn.Dropout(dropout_rate))
            fc_layers.extend([
                nn.Linear(in_features, hidden),
                act_fn(),
            ])
            in_features = hidden

        if dropout_rate > 0:
            fc_layers.append(nn.Dropout(dropout_rate))
        fc_layers.append(nn.Linear(in_features, num_classes))

        self.classifier = nn.Sequential(*fc_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @classmethod
    def from_config(cls, config: dict) -> "CustomCNN":
        arch = config.get("architecture", config) if isinstance(config.get("architecture"), dict) else config
        return cls(
            filters=arch.get("filters", arch.get("channels", (32, 64, 128))),
            kernel_size=arch.get("kernel_size", 3),
            convs_per_block=arch.get("convs_per_block", 2),
            activation=arch.get("activation", "relu"),
            pooling=arch.get("pooling", "max"),
            use_batchnorm=arch.get("use_batchnorm", True),
            fc_neurons=arch.get("fc_neurons", arch.get("fc_hidden", (256,))),
            dropout_rate=arch.get("dropout_rate", arch.get("fc_dropout", 0.5)),
            conv_dropout=arch.get("conv_dropout", 0.0),
            num_classes=arch.get("num_classes", config.get("num_classes", 10)),
            img_size=arch.get("img_size", config.get("img_size", 32)),
        )

    def get_architecture_config(self) -> dict:
        """Retorna a descrição completa da arquitetura (salva automaticamente em config.json)."""
        spec = self._arch_spec
        filters_per_conv = [f for f in spec["filters"] for _ in range(spec["convs_per_block"])]
        kernels_per_conv = [k for k in spec["block_kernels"] for _ in range(spec["convs_per_block"])]
        num_conv = len(filters_per_conv)
        num_fc = len(spec["fc_neurons"]) + 1
        pool_desc, _ = POOLING_LAYERS[spec["pooling"]]
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "model_type": "CustomCNN",
            "input_shape": [3, spec["img_size"], spec["img_size"]],
            "num_conv_blocks": len(spec["filters"]),
            "convs_per_block": spec["convs_per_block"],
            "num_conv_layers": num_conv,
            "num_fc_layers": num_fc,
            "total_parametric_layers": num_conv + num_fc,
            "filters": spec["filters"],
            "filters_per_conv_layer": filters_per_conv,
            "kernel_size": spec["kernel_size"],
            "kernel_sizes_per_conv_layer": kernels_per_conv,
            "activation": spec["activation"],
            "pooling": pool_desc,
            "num_pooling_layers": len(spec["filters"]),
            "use_batchnorm": spec["use_batchnorm"],
            "num_batchnorm_layers": num_conv if spec["use_batchnorm"] else 0,
            "conv_dropout": spec["conv_dropout"],
            "dropout_rate": spec["dropout_rate"],
            "fc_neurons": spec["fc_neurons"],
            "fc_layers_neurons": spec["fc_neurons"] + [spec["num_classes"]],
            "num_classes": spec["num_classes"],
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
        }