"""Experimentos arquiteturais da CNN própria — Pessoa 1.

Parte exatamente do baseline oficial da Pessoa 2 (`p2_baseline`: 3 blocos conv 32-64-128,
2 convs/bloco, kernel 3x3, BN, FC 256, dropout 0.5) e mantém IDÊNTICOS todos os
hiperparâmetros de treino (SGD, lr=0.01, momentum=0.9, nesterov=True, weight_decay=5e-4,
cosine, 30 épocas, batch 128, 32x32, cifar10, augment=True, seed=42, amp=False):

    1. p1_exp1_kernel5   -> altera apenas kernel_size para 5 (padding=2 preserva dimensões)
    2. p1_exp2_dropout02 -> altera apenas dropout_rate das camadas FC para 0.2 (era 0.5)

Regra do conjunto de teste:
    Ao final, compara `best_val_acc` com o vencedor atual da Pessoa 2
    (`p2_exp2_profundidade_4blocos`, 89,82% val). `evaluate_test_from_checkpoint()` só é
    chamado se algum experimento da Pessoa 1 superar esse valor na validação.

Uso (a partir da raiz do repositório):
    python experiments/p1_cnn_experiments.py --smoke-test   # validação rápida (1 época, 512 imgs)
    python experiments/p1_cnn_experiments.py                # treino oficial completo (30 épocas)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.custom_cnn import CustomCNN  # noqa: E402
from src.engine import evaluate_test_from_checkpoint, run_experiment  # noqa: E402
from src.utils import load_json, resolve_path  # noqa: E402

# Hiperparâmetros idênticos ao baseline oficial da Pessoa 2 (p2_baseline).
BASE_TRAIN_CONFIG = {
    "author": "p1",
    "epochs": 30,
    "batch_size": 128,
    "optimizer": "sgd",
    "lr": 0.01,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 5e-4,
    "scheduler": "cosine",
    "img_size": 32,
    "augment": True,
    "normalization": "cifar10",
    "seed": 42,
    "amp": False,
    "checkpoint_dir": "checkpoints",
}

# Arquitetura do baseline oficial (p2_baseline).
BASE_ARCH = {
    "filters": [32, 64, 128],
    "convs_per_block": 2,
    "kernel_size": 3,
    "fc_neurons": [256],
    "use_batchnorm": True,
    "dropout_rate": 0.5,
}

# Variações controladas da Pessoa 1 (altera-se apenas 1 característica por experimento).
EXPERIMENTS = {
    "kernel5": {
        "experiment_name": "p1_exp1_kernel5",
        "model_name": "CustomCNN-Kernel5",
        "description": (
            "Experimento 1 (P1): Aumento do tamanho de kernel de 3x3 para 5x5 "
            "(padding=2 preservando dimensões espaciais; demais hiperparâmetros idênticos ao p2_baseline)."
        ),
        "arch_overrides": {"kernel_size": 5},
    },
    "dropout02": {
        "experiment_name": "p1_exp2_dropout02",
        "model_name": "CustomCNN-Dropout02",
        "description": (
            "Experimento 2 (P1): Redução do Dropout das camadas FC de 0.5 para 0.2 "
            "(demais hiperparâmetros e arquitetura idênticos ao p2_baseline)."
        ),
        "arch_overrides": {"dropout_rate": 0.2},
    },
}

P2_WINNER_DIR = "results/p2_exp2_profundidade_4blocos"
P2_WINNER_FALLBACK_VAL_ACC = 0.8982
SMOKE_SUBSET, SMOKE_EPOCHS = 512, 1


def make_config(exp_key: str, args: argparse.Namespace) -> dict:
    spec = EXPERIMENTS[exp_key]
    arch = {**BASE_ARCH, **spec["arch_overrides"]}
    name = f"p1_smoke_{exp_key}" if args.smoke_test else spec["experiment_name"]
    return {
        **BASE_TRAIN_CONFIG,
        "experiment_name": name,
        "model_name": spec["model_name"],
        "description": spec["description"],
        "smoke_test": args.smoke_test,
        "subset_size": SMOKE_SUBSET if args.smoke_test else None,
        "epochs": SMOKE_EPOCHS if args.smoke_test else args.epochs,
        "num_workers": args.num_workers,
        "architecture": arch,
    }


def get_p2_best_val_acc() -> tuple[str, float]:
    """Lê a melhor acurácia de validação da Pessoa 2 em results/ (com fallback seguro)."""
    p2_metrics = resolve_path(P2_WINNER_DIR) / "metrics.json"
    if p2_metrics.exists():
        met = load_json(p2_metrics)
        return met.get("experiment_name", "p2_exp2_profundidade_4blocos"), float(met["best_val_acc"])
    return "p2_exp2_profundidade_4blocos", P2_WINNER_FALLBACK_VAL_ACC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-test", action="store_true",
                        help=f"teste rápido ({SMOKE_SUBSET} imagens, {SMOKE_EPOCHS} época)")
    parser.add_argument("--experiments", nargs="+", choices=list(EXPERIMENTS),
                        default=list(EXPERIMENTS))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs: list[tuple[dict, dict]] = []

    for key in args.experiments:
        cfg = make_config(key, args)
        print("\n" + "=" * 84)
        print(f"[p1] {cfg['experiment_name']} | {cfg['description']}")
        print(f"[p1] arch={cfg['architecture']} | epochs={cfg['epochs']} | subset={cfg['subset_size']}")
        print("=" * 84)
        metrics = run_experiment(lambda c=cfg: CustomCNN.from_config(c), cfg, run_test=False)
        runs.append((cfg, metrics))

    if args.smoke_test:
        for _, met in runs:
            exp_dir = resolve_path("results") / met["experiment_name"]
            assert met["test"] is None, "Teste não deveria ter sido avaliado no smoke test!"
            for fname in ("config.json", "metrics.json", "learning_curves.png", "confusion_matrix.png"):
                assert (exp_dir / fname).exists(), f"Arquivo ausente: {exp_dir / fname}"
        print("\n[p1] Smoke test concluído com sucesso (artefatos validados, test=None).")
        return

    # Comparação final com o vencedor atual da CNN própria (Pessoa 2).
    p2_name, p2_val = get_p2_best_val_acc()
    best_cfg, best_met = max(
        runs,
        key=lambda item: (item[1]["best_val_acc"], -item[1]["validation"]["loss"]),
    )

    print("\n[p1] Resumo dos experimentos da Pessoa 1 (validação):")
    for _, met in sorted(runs, key=lambda item: item[1]["best_val_acc"], reverse=True):
        print(f"  {met['experiment_name']:<26} best_val_acc={100 * met['best_val_acc']:6.2f}% "
              f"(época {met['best_epoch']}) | parâm={met['params']['total']:,} "
              f"| treino={met['training_time']['total_s'] / 60:.1f} min")
    print(f"  Referência P2 ({p2_name}): best_val_acc={100 * p2_val:6.2f}%")

    if best_met["best_val_acc"] > p2_val:
        exp_dir = resolve_path("results") / best_met["experiment_name"]
        print(f"\n[p1] {best_met['experiment_name']} superou {p2_name} na validação "
              f"({100 * best_met['best_val_acc']:.2f}% > {100 * p2_val:.2f}%). "
              "Executando avaliação final no conjunto de TESTE...")
        final_met = evaluate_test_from_checkpoint(
            CustomCNN.from_config(best_cfg), exp_dir, run_test=True
        )
        print(f"[p1] TESTE ({best_met['experiment_name']}): "
              f"acurácia={100 * final_met['test']['accuracy']:.2f}%")
    else:
        print(f"\n[p1] Nenhum experimento da P1 superou {p2_name} ({100 * p2_val:.2f}% val). "
              "Conjunto de TESTE NÃO foi acessado; o vencedor da CNN própria permanece "
              f"{p2_name}.")


if __name__ == "__main__":
    main()
