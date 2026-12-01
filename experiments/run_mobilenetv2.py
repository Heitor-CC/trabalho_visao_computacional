"""Experimentos de Transfer Learning com MobileNetV2 no CIFAR-10 (Pessoa 4).

Segue exatamente o mesmo protocolo experimental de `experiments/run_resnet18.py` (Pessoa 3):
    img_size=128, normalization="imagenet", optimizer="adamw", weight_decay=1e-4,
    scheduler="cosine", epochs=30, batch_size=128 (fallback automático para 64 em caso de OOM),
    amp=True (em CUDA), freeze_bn_stats=True, seed=42, augment=True.

Estratégias padrão (3 rodadas oficiais):
    1. p4_mobilenetv2_frozen_128  (backbone congelado, lr=1e-3)
    2. p4_mobilenetv2_partial_128 (features.14..18 + classifier, lr=3e-4)
    3. p4_mobilenetv2_full_128    (fine-tuning completo, lr=1e-4)
    (opcional via --strategies scratch: treino do zero com lr=1e-3)

O conjunto de TESTE NÃO é usado aqui (`run_test=False` sempre): a escolha do vencedor e a
avaliação final única no teste são feitas em `experiments/evaluate_best_mobilenetv2.py`.

Uso (a partir da raiz do repositório):
    python experiments/run_mobilenetv2.py --smoke-test   # validação rápida (1 época, 512 imgs)
    python experiments/run_mobilenetv2.py                # 3 estratégias oficiais (30 épocas)
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from models.mobilenet import (  # noqa: E402
    STRATEGIES,
    build_mobilenet_v2,
    describe_trainable_layers,
    format_trainable_layers,
)
from src.engine import run_experiment  # noqa: E402
from src.utils import load_json, resolve_path  # noqa: E402

DEFAULT_STRATEGIES = ("frozen", "partial", "full")

# Hiperparâmetros idênticos aos de `experiments/run_resnet18.py` (Pessoa 3).
COMMON_HPARAMS = {
    "optimizer": "adamw",
    "weight_decay": 1e-4,
    "scheduler": "cosine",
    "label_smoothing": 0.0,
    "early_stopping_patience": None,
    "seed": 42,
    "checkpoint_dir": "checkpoints",
}

STRATEGY_HPARAMS = {
    "frozen": {
        "lr": 1e-3,
        "description": "MobileNetV2 ImageNet com backbone congelado; treina apenas o classificador.",
    },
    "partial": {
        "lr": 3e-4,
        "description": (
            "MobileNetV2 ImageNet com estágio final (features.14..18) + classificador descongelados."
        ),
    },
    "full": {
        "lr": 1e-4,
        "description": "Fine-tuning completo da MobileNetV2 a partir dos pesos ImageNet.",
    },
    "scratch": {
        "lr": 1e-3,
        "description": "MobileNetV2 treinada do zero (sem pesos ImageNet).",
    },
}

SMOKE_SUBSET, SMOKE_EPOCHS = 512, 1
OOM_FALLBACK_BATCH_SIZE = 64
EXPECTED_ARTIFACTS = (
    "config.json", "metrics.json", "model_summary.txt",
    "learning_curves.png", "confusion_matrix.png",
)


def experiment_name(strategy: str, img_size: int, smoke: bool) -> str:
    if smoke:
        return f"p4_smoke_mobilenetv2_{strategy}"
    return f"p4_mobilenetv2_{strategy}_{img_size}"


def make_config(strategy: str, args: argparse.Namespace, batch_size: int | None = None) -> dict:
    hp = STRATEGY_HPARAMS[strategy]
    trainable_layers = describe_trainable_layers(
        build_mobilenet_v2(strategy=strategy, pretrained=False)
    )
    return {
        "experiment_name": experiment_name(strategy, args.img_size, args.smoke_test),
        "author": "p4",
        "model_name": f"MobileNetV2-{strategy}",
        "description": hp["description"],
        "smoke_test": args.smoke_test,
        # Dados (idênticos à P3)
        "img_size": args.img_size,
        "augment": True,
        "normalization": "imagenet",
        "batch_size": batch_size if batch_size is not None else args.batch_size,
        "num_workers": args.num_workers,
        "subset_size": SMOKE_SUBSET if args.smoke_test else None,
        # Otimização
        "epochs": SMOKE_EPOCHS if args.smoke_test else args.epochs,
        **COMMON_HPARAMS,
        "lr": hp["lr"],
        "amp": torch.cuda.is_available(),
        # Metadados de Transfer Learning
        "strategy": strategy,
        "pretrained_weights": None if strategy == "scratch" else "IMAGENET1K_V1",
        "freeze_bn_stats": True,
        "trainable_layers": trainable_layers,
    }


def run_strategy(strategy: str, args: argparse.Namespace) -> dict:
    """Executa uma estratégia com fallback automático para batch_size=64 em caso de OOM."""
    batch_size = args.batch_size
    while True:
        config = make_config(strategy, args, batch_size=batch_size)
        print("\n" + "=" * 88)
        print(f"[mobilenetv2] {config['experiment_name']} | {config['description']}")
        print(f"[mobilenetv2] lr={config['lr']:g} | img_size={config['img_size']} "
              f"| batch={config['batch_size']} | épocas={config['epochs']} | amp={config['amp']}")
        print(format_trainable_layers(config["trainable_layers"]))
        print("=" * 88)
        try:
            return run_experiment(
                lambda s=strategy: build_mobilenet_v2(strategy=s),
                config,
                run_test=False,
            )
        except torch.cuda.OutOfMemoryError:
            if batch_size <= OOM_FALLBACK_BATCH_SIZE:
                raise
            print(f"[mobilenetv2] AVISO: OOM na GPU com batch_size={batch_size}. "
                  f"Limpando cache CUDA e tentando novamente com batch_size={OOM_FALLBACK_BATCH_SIZE}...")
            gc.collect()
            torch.cuda.empty_cache()
            batch_size = OOM_FALLBACK_BATCH_SIZE


def check_smoke_artifacts(metrics: dict) -> None:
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
                        help=f"validação rápida ({SMOKE_SUBSET} imagens, {SMOKE_EPOCHS} época)")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES,
                        default=list(DEFAULT_STRATEGIES))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[mobilenetv2] PyTorch {torch.__version__} | CUDA disponível: {torch.cuda.is_available()}")
    results = []
    for strategy in args.strategies:
        metrics = run_strategy(strategy, args)
        if args.smoke_test:
            check_smoke_artifacts(metrics)
        results.append(metrics)

    print("\n[mobilenetv2] Resumo (validação — o teste NÃO foi usado):")
    for m in sorted(results, key=lambda m: (m["best_val_acc"], -m["validation"]["loss"]), reverse=True):
        print(f"  {m['experiment_name']:<34} best_val_acc={100 * m['best_val_acc']:6.2f}% "
              f"(época {m['best_epoch']}) | val_loss={m['validation']['loss']:.4f} "
              f"| treino {m['training_time']['total_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
