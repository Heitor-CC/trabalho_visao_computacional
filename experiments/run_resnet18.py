"""Experimentos de Transfer Learning com ResNet18 no CIFAR-10.

Treina a ResNet18 com 4 estratégias de congelamento e registra tudo pela infraestrutura comum
(`src.engine.run_experiment`). O conjunto de TESTE NÃO é usado aqui (run_test=False sempre):
a escolha do melhor modelo é feita depois, pela validação, em `evaluate_best_resnet18.py`.

Uso (a partir da raiz do repositório):
    python experiments/run_resnet18.py --smoke-test              # validação rápida do pipeline
    python experiments/run_resnet18.py                           # 4 rodadas oficiais (128px)
    python experiments/run_resnet18.py --strategies full --diff-lr
    python experiments/run_resnet18.py --img-size 64             # GPU/tempo limitados

Saídas: results/p3_resnet18_<estratégia>_<img_size>/ e checkpoints/p3_resnet18_.../best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # permite "from src..." rodando de qualquer diretório

import torch  # noqa: E402

from models.resnet import (  # noqa: E402
    STRATEGIES,
    build_resnet18,
    describe_trainable_layers,
    format_trainable_layers,
)
from src.engine import build_config, run_experiment  # noqa: E402
from src.utils import load_json, resolve_path, set_seed  # noqa: E402

# --------------------------------------------------------------------------------------
# Hiperparâmetros
# --------------------------------------------------------------------------------------
# Comuns a todas as estratégias (mantidos constantes para a comparação ser justa).
COMMON_HPARAMS = {
    "optimizer": "adamw",      # Adam com weight decay desacoplado (bom padrão p/ fine-tuning)
    "weight_decay": 1e-4,      # regularização L2 leve (pesos pré-treinados já são "bons")
    "scheduler": "cosine",     # LR decai suavemente até ~0 ao longo das épocas
    "label_smoothing": 0.0,
    "early_stopping_patience": None,  # nº fixo de épocas p/ todas as estratégias
}

# LR por estratégia: quanto MAIS pesos pré-treinados são ajustados, MENOR o LR, para não
# destruir as características aprendidas no ImageNet ("catastrophic forgetting").
STRATEGY_HPARAMS = {
    "frozen": {"lr": 1e-3, "description": "Backbone ImageNet congelado; treina apenas a FC."},
    "partial": {"lr": 3e-4, "description": "Backbone ImageNet com layer4 + FC treináveis."},
    "full": {"lr": 1e-4, "description": "Fine-tuning completo a partir dos pesos ImageNet."},
    "scratch": {"lr": 1e-3, "description": "Mesma ResNet18 treinada do zero (sem ImageNet)."},
}

# LR diferencial (--diff-lr, só em "full"): backbone com LR baixo, cabeça nova com LR alto.
DIFF_LR_BACKBONE, DIFF_LR_HEAD = 1e-4, 1e-3

SMOKE_SUBSET, SMOKE_EPOCHS = 2000, 2
EXPECTED_ARTIFACTS = ("config.json", "metrics.json", "model_summary.txt",
                      "learning_curves.png", "confusion_matrix.png")


# --------------------------------------------------------------------------------------
# Construção do config
# --------------------------------------------------------------------------------------
def experiment_name(strategy: str, img_size: int, diff_lr: bool, smoke: bool) -> str:
    """Ex.: resnet18_full_difflr_128 (oficial) ou smoke_resnet18_full (smoke test)."""
    variant = f"{strategy}_difflr" if diff_lr else strategy
    if smoke:
        return f"smoke_resnet18_{variant}"
    return f"resnet18_{variant}_{img_size}"


def make_config(strategy: str, args: argparse.Namespace) -> dict:
    """Monta o config do experimento (salvo integralmente em config.json pelo engine)."""
    diff_lr = args.diff_lr and strategy == "full"
    hp = STRATEGY_HPARAMS[strategy]
    description = hp["description"]
    if diff_lr:
        description += (f" LR diferencial: backbone {DIFF_LR_BACKBONE:g}, "
                        f"FC {DIFF_LR_HEAD:g}.")

    # Descrição das camadas treináveis (modelo sem download de pesos: o padrão de
    # requires_grad depende só da estratégia, não dos valores dos pesos).
    trainable_layers = describe_trainable_layers(build_resnet18(strategy=strategy,
                                                                pretrained=False))
    config = {
        "experiment_name": experiment_name(strategy, args.img_size, diff_lr, args.smoke_test),
        "author": "p3",  # exigido pelo contrato de src/engine.py (AUTHORS = p1..p4)
        "model_name": f"ResNet18-{strategy}" + ("-difflr" if diff_lr else ""),
        "description": description,
        "smoke_test": args.smoke_test,
        # Dados (Transfer Learning: normalização do ImageNet e imagens ampliadas)
        "img_size": args.img_size,
        "augment": True,
        "normalization": "imagenet",
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "subset_size": SMOKE_SUBSET if args.smoke_test else None,
        # Otimização
        "epochs": SMOKE_EPOCHS if args.smoke_test else args.epochs,
        **COMMON_HPARAMS,
        "lr": DIFF_LR_BACKBONE if diff_lr else hp["lr"],
        "amp": torch.cuda.is_available(),  # mixed precision só faz sentido em GPU CUDA
        # Metadados de Transfer Learning (registrados para o relatório)
        "strategy": strategy,
        "pretrained_weights": None if strategy == "scratch" else "IMAGENET1K_V1",
        "freeze_bn_stats": True,
        "diff_lr": diff_lr,
        "lr_head": DIFF_LR_HEAD if diff_lr else None,
        "trainable_layers": trainable_layers,
    }
    return config


def make_diff_lr_optimizer(model: torch.nn.Module, cfg: dict):
    """AdamW com 2 grupos (backbone / FC) + cosine annealing aplicado a ambos.

    O grupo 0 é o backbone, então o "lr" registrado no histórico (param_groups[0]) corresponde
    a config["lr"]; o LR da FC é sempre 10x maior e decai na mesma proporção.
    """
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    head = [p for p in model.fc.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": cfg["lr"]}, {"params": head, "lr": cfg["lr_head"]}],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    return optimizer, scheduler


# --------------------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------------------
def run_strategy(strategy: str, args: argparse.Namespace) -> dict:
    """Treina/valida uma estratégia (run_test=False) e retorna o metrics.json resultante."""
    config = make_config(strategy, args)
    print("\n" + "=" * 88)
    print(f"[resnet18] {config['experiment_name']} | {config['description']}")
    print(f"[resnet18] lr={config['lr']:g}" + (f" (FC {config['lr_head']:g})" if config["diff_lr"] else "")
          + f" | img_size={config['img_size']} | batch={config['batch_size']} "
          f"| épocas={config['epochs']} | amp={config['amp']}")
    print(format_trainable_layers(config["trainable_layers"]))
    print("=" * 88)

    if config["diff_lr"]:
        # Otimizador customizado exige a instância do modelo: fixamos a seed ANTES de criá-lo
        # (a FC nova recebe a mesma inicialização que receberia via factory).
        cfg = build_config(config)
        set_seed(cfg["seed"], cfg["deterministic"])
        model = build_resnet18(strategy=strategy)
        optimizer, scheduler = make_diff_lr_optimizer(model, cfg)
        return run_experiment(model, config, run_test=False,
                              optimizer=optimizer, scheduler=scheduler)

    # Caso padrão: factory -> run_experiment fixa a seed antes de inicializar os pesos.
    return run_experiment(lambda: build_resnet18(strategy=strategy), config, run_test=False)


def check_smoke_artifacts(metrics: dict) -> None:
    """Confere os artefatos do smoke test e que o teste NÃO foi avaliado."""
    exp_dir = resolve_path("results") / metrics["experiment_name"]
    missing = [f for f in EXPECTED_ARTIFACTS if not (exp_dir / f).exists()]
    assert not missing, f"Artefatos ausentes em {exp_dir}: {missing}"
    saved = load_json(exp_dir / "metrics.json")
    assert saved["test"] is None, "O conjunto de teste não deveria ter sido avaliado!"
    assert len(saved["history"]["epoch"]) == SMOKE_EPOCHS
    print(f"[smoke] OK: {exp_dir.name} | artefatos completos | test=None")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-test", action="store_true",
                        help=f"subset de {SMOKE_SUBSET} imagens e {SMOKE_EPOCHS} épocas")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--diff-lr", action="store_true",
                        help=f"LR diferencial em 'full' (backbone {DIFF_LR_BACKBONE:g}, "
                             f"FC {DIFF_LR_HEAD:g})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[resnet18] PyTorch {torch.__version__} | CUDA disponível: {torch.cuda.is_available()}")
    results = []
    for strategy in args.strategies:
        metrics = run_strategy(strategy, args)
        if args.smoke_test:
            check_smoke_artifacts(metrics)
        results.append(metrics)

    print("\n[resnet18] Resumo (validação — o teste NÃO foi usado):")
    for m in sorted(results, key=lambda m: m["best_val_acc"], reverse=True):
        print(f"  {m['experiment_name']:<36} best_val_acc={100 * m['best_val_acc']:6.2f}% "
              f"(época {m['best_epoch']}) | treino {m['training_time']['total_s'] / 60:.1f} min")


if __name__ == "__main__":  # obrigatório no Windows (DataLoader com num_workers > 0)
    main()
