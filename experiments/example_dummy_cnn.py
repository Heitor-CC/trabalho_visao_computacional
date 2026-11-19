"""Smoke test da infraestrutura comum (Pessoa 1).

Valida o pipeline de ponta a ponta com uma CNN mínima:
    download/leitura do CIFAR-10 em ./data -> split_indices.json -> treino -> config.json,
    metrics.json, plots -> bloqueio do teste -> avaliação final no teste -> consolidação.

Uso (a partir da raiz do repositório):
    python experiments/example_dummy_cnn.py --smoke-test     # ~2000 imagens, 2 épocas
    python experiments/example_dummy_cnn.py --epochs 5       # dataset completo (45k/5k)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # permite "from src..." rodando de qualquer diretório

import torch.nn as nn  # noqa: E402

from src.data import get_test_loader  # noqa: E402
from src.engine import evaluate_test_from_checkpoint, run_experiment  # noqa: E402
from src.utils import load_json, resolve_path  # noqa: E402


class DummyCNN(nn.Module):
    """CNN mínima apenas para testar a infraestrutura (NÃO é o baseline do trabalho)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-test", action="store_true",
                        help="subset rápido (2000 imagens de treino) e 2 épocas")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--skip-consolidate", action="store_true")
    args = parser.parse_args()

    config = {
        "experiment_name": "smoke_dummy_cnn" if args.smoke_test else "dummy_cnn",
        "author": "p1",
        "model_name": "DummyCNN",
        "description": "Smoke test da infraestrutura comum",
        "smoke_test": args.smoke_test,
        "subset_size": 2000 if args.smoke_test else None,
        "epochs": 2 if args.smoke_test else args.epochs,
        "batch_size": 128,
        "optimizer": "sgd",
        "lr": 0.05,
        "scheduler": "cosine",
        "img_size": 32,
        "augment": True,
        "normalization": "cifar10",
        "num_workers": args.num_workers,
    }

    # 1) Treino + validação + artefatos (o teste NÃO é usado aqui).
    metrics = run_experiment(DummyCNN, config)
    exp_dir = resolve_path("results") / metrics["experiment_name"]

    # 2) Verifica que o conjunto de teste está bloqueado sem run_test=True.
    try:
        get_test_loader()
        raise AssertionError("O test_loader deveria estar bloqueado sem run_test=True!")
    except PermissionError:
        print("[smoke] OK: acesso ao teste bloqueado sem run_test=True")

    # 3) Avaliação final no teste a partir do checkpoint (fluxo pós-seleção pela validação).
    evaluate_test_from_checkpoint(DummyCNN(), exp_dir, run_test=True)

    # 4) Checagem dos artefatos gerados.
    expected = ["config.json", "metrics.json", "model_summary.txt", "learning_curves.png",
                "confusion_matrix.png", "confusion_matrix_test.png"]
    missing = [f for f in expected if not (exp_dir / f).exists()]
    assert not missing, f"Artefatos ausentes: {missing}"
    final = load_json(exp_dir / "metrics.json")
    assert final["test"] is not None and len(final["history"]["epoch"]) == config["epochs"]
    assert resolve_path("data/split_indices.json").exists()
    print(f"[smoke] OK: artefatos em {exp_dir} | val_acc={final['best_val_acc']:.4f} "
          f"| test_acc={final['test']['accuracy']:.4f}")

    # 5) Consolidação dos resultados.
    if not args.skip_consolidate:
        sys.path.insert(0, str(ROOT / "scripts"))
        from consolidate_results import consolidate  # noqa: E402

        consolidate(include_smoke=args.smoke_test)
    print("[smoke] Pipeline validado com sucesso!")


if __name__ == "__main__":  # guarda obrigatória no Windows (DataLoader com num_workers > 0)
    main()

