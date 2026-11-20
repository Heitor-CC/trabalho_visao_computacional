"""CNN própria configurável (Pessoas 1 e 2).

Recebe os parâmetros arquiteturais via argumentos ou dicionário de configuração
(`CustomCNN.from_config(...)`) e expõe `get_architecture_config()`, que o
`src.engine.run_experiment()` grava automaticamente em `config.json` para o relatório.

Exemplos:
    # 1) Via argumentos diretos
    baseline = CustomCNN()
    sem_bn   = CustomCNN(use_batchnorm=False)
    kernel5  = CustomCNN(kernel_size=5)
    profunda = CustomCNN(filters=(32, 64, 128, 256), fc_neurons=(256,), dropout_rate=0.5)

    # 2) Via dicionário de configuração
    arch_cfg = {
        "filters": [32, 64, 128],
        "convs_per_block": 2,
        "kernel_size": 3,
        "activation": "relu",
        "pooling": "max",
        "fc_neurons": [256],
        "use_batchnorm": True,
        "dropout_rate": 0.5,
        "conv_dropout": 0.0,
    }
    model = CustomCNN.from_config(arch_cfg)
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
    "max": ("MaxPool2d(kernel_size=2)", lambda: nn.MaxPool2d(2)),
    "avg": ("AvgPool2d(kernel_size=2)", lambda: nn.AvgPool2d(2)),
}


def _to_int_tuple(value: int | Sequence[int] | None) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, int):
        return (value,)
    return tuple(int(v) for v in value)


class ConvBlock(nn.Module):
    """[Conv -> (BN) -> Ativação] x convs_per_block -> Pooling 2x2 -> (Dropout2d)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        convs_per_block: int = 2,
        use_batchnorm: bool = True,
        dropout: float = 0.0,
        activation: str = "relu",
        pooling: str = "max",
    ):
        super().__init__()
        act_fn = ACTIVATIONS[activation]
        _, pool_fn = POOLING_LAYERS[pooling]

        layers: list[nn.Module] = []
        for i in range(convs_per_block):
            layers.append(
                nn.Conv2d(
                    in_ch if i == 0 else out_ch,
                    out_ch,
                    kernel_size,
                    padding=kernel_size // 2,
                    bias=not use_batchnorm,
                )
            )
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(act_fn())
        layers.append(pool_fn())
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN(nn.Module):
    """CNN própria configurável para CIFAR-10 (entrada 3x32x32 por padrão).

    Args:
        channels: nº de filtros de cada bloco convolucional (cada bloco reduz a resolução /2).
        filters: alias de `channels` (aceito para maior clareza em dicts de configuração).
        kernel_size: tamanho do kernel (`int` único ou sequência com um valor por bloco).
        convs_per_block: nº de camadas convolucionais por bloco.
        activation: função de ativação ("relu" | "leaky_relu" | "gelu" | "elu").
        pooling: tipo de pooling 2x2 ao final de cada bloco ("max" | "avg").
        use_batchnorm: aplica BatchNorm2d após cada convolução.
        conv_dropout: taxa de Dropout2d ao final de cada bloco (0.0 = desativado).
        fc_hidden: neurônios das camadas totalmente conectadas ocultas (vazio = só saída).
        fc_neurons: alias de `fc_hidden` (aceita `int`, `list[int]` ou `tuple[int, ...]`).
        fc_dropout: taxa de Dropout antes de cada camada FC.
        dropout_rate: alias de `fc_dropout`.
        num_classes: nº de classes de saída.
        img_size: resolução de entrada (para calcular a dimensão do flatten).
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128),
        kernel_size: int | Sequence[int] = 3,
        convs_per_block: int = 2,
        use_batchnorm: bool = True,
        conv_dropout: float = 0.0,
        fc_hidden: int | Sequence[int] | None = (256,),
        fc_dropout: float = 0.5,
        num_classes: int = 10,
        img_size: int = 32,
        *,
        filters: Sequence[int] | None = None,
        fc_neurons: int | Sequence[int] | None = None,
        dropout_rate: float | None = None,
        activation: str = "relu",
        pooling: str = "max",
    ):
        super().__init__()
        activation = activation.lower()
        pooling = pooling.lower()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation deve ser um de {list(ACTIVATIONS)}, recebido: {activation!r}")
        if pooling not in POOLING_LAYERS:
            raise ValueError(f"pooling deve ser um de {list(POOLING_LAYERS)}, recebido: {pooling!r}")

        resolved_channels = _to_int_tuple(filters if filters is not None else channels)
        if not resolved_channels:
            raise ValueError("Informe ao menos um bloco convolucional em channels/filters.")
        if isinstance(kernel_size, int):
            block_kernels = (int(kernel_size),) * len(resolved_channels)
        else:
            block_kernels = _to_int_tuple(kernel_size)
            if len(block_kernels) != len(resolved_channels):
                raise ValueError("kernel_size em sequência deve ter o mesmo tamanho que filters/channels.")

        resolved_fc = _to_int_tuple(fc_neurons if fc_neurons is not None else fc_hidden)
        resolved_fc_dropout = float(dropout_rate if dropout_rate is not None else fc_dropout)
        conv_dropout = float(conv_dropout)

        blocks: list[nn.Module] = []
        in_ch = 3
        for out_ch, k in zip(resolved_channels, block_kernels):
            blocks.append(
                ConvBlock(
                    in_ch,
                    out_ch,
                    kernel_size=k,
                    convs_per_block=convs_per_block,
                    use_batchnorm=use_batchnorm,
                    dropout=conv_dropout,
                    activation=activation,
                    pooling=pooling,
                )
            )
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)

        spatial = img_size // (2 ** len(resolved_channels))
        if spatial < 1:
            raise ValueError("Muitos blocos para a resolução de entrada informada.")

        act_fn = ACTIVATIONS[activation]
        fc_layers: list[nn.Module] = [nn.Flatten()]
        in_features = in_ch * spatial * spatial
        for hidden in resolved_fc:
            if resolved_fc_dropout > 0:
                fc_layers.append(nn.Dropout(resolved_fc_dropout))
            fc_layers += [nn.Linear(in_features, hidden), act_fn()]
            in_features = hidden
        if resolved_fc_dropout > 0:
            fc_layers.append(nn.Dropout(resolved_fc_dropout))
        fc_layers.append(nn.Linear(in_features, num_classes))
        self.classifier = nn.Sequential(*fc_layers)

        # Guarda a especificação resolvida para exportação automática no config.json.
        self._arch_spec = {
            "filters": list(resolved_channels),
            "convs_per_block": int(convs_per_block),
            "block_kernels": list(block_kernels),
            "kernel_size": block_kernels[0] if len(set(block_kernels)) == 1 else list(block_kernels),
            "activation": activation,
            "pooling": pooling,
            "use_batchnorm": bool(use_batchnorm),
            "conv_dropout": conv_dropout,
            "fc_neurons": list(resolved_fc),
            "dropout_rate": resolved_fc_dropout,
            "num_classes": int(num_classes),
            "img_size": int(img_size),
        }

    @classmethod
    def from_config(cls, config: dict) -> "CustomCNN":
        """Constrói a CustomCNN a partir de um dicionário de arquitetura ou do config completo."""
        arch = config.get("architecture", config) if isinstance(config.get("architecture"), dict) else config
        kwargs: dict = {}
        key_map = {
            "filters": "filters",
            "channels": "channels",
            "kernel_size": "kernel_size",
            "convs_per_block": "convs_per_block",
            "activation": "activation",
            "pooling": "pooling",
            "use_batchnorm": "use_batchnorm",
            "conv_dropout": "conv_dropout",
            "fc_neurons": "fc_neurons",
            "fc_hidden": "fc_hidden",
            "dropout_rate": "dropout_rate",
            "fc_dropout": "fc_dropout",
            "num_classes": "num_classes",
            "img_size": "img_size",
        }
        for src_key, dst_key in key_map.items():
            if src_key in arch and arch[src_key] is not None:
                kwargs[dst_key] = arch[src_key]
        if "img_size" not in kwargs and "img_size" in config:
            kwargs["img_size"] = config["img_size"]
        return cls(**kwargs)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
