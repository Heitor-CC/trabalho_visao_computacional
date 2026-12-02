"""Experimentos de Transfer Learning com ResNet18 no CIFAR-10 (mesmo LR, múltiplas seeds).

Protocolo (v2):
    * Estratégias: frozen (só FC), partial (layer3 + layer4 + FC), full (rede inteira, ImageNet)
      e scratch (rede inteira, sem ImageNet — controle).
    * MESMO learning rate para todas as estratégias (padrão: 1e-4), para que a comparação entre
      estratégias não seja confundida por LRs diferentes.
    * 3 seeds por configuração (média ± desvio padrão). A seed controla a inicialização da FC
      (e de toda a rede em "scratch"), o embaralhamento dos batches e a augmentation. O split
      treino/validação é SEMPRE o mesmo (data/split_indices.json, seed 42).
    * 30 épocas para estratégias pré-treinadas; 50 para "scratch" (converge mais devagar).

Tudo é registrado pela infraestrutura comum (`src.engine.run_experiment`), com run_test=False:
o conjunto de TESTE não é usado aqui. Um manifesto com seeds, LR, épocas, versões e o comando
exato fica em results/summary/resnet18_sweep_manifest.json (reprodutibilidade).

Uso (a partir da raiz do repositório):
    python experiments/run_resnet18.py --smoke-test                  # validação rápida do pipeline
    python experiments/run_resnet18.py                               # 4 estratégias x 3 seeds
    python experiments/run_resnet18.py --strategies full --seeds 42
    python experiments/run_resnet18.py --skip-existing               # retoma uma grade interrompida

Saídas: results/p3_resnet18_<estratégia>_lr<lr>_seed<seed>_<img_size>/ e checkpoints/...
Resumo: python experiments/summarize_resnet18_sweep.py
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Reduz fragmentação da memória da GPU (essencial em GPUs pequenas, ex.: 2 GB). Precisa ser
# definido antes do primeiro uso de CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(ROOT))  # permite "from src..." rodando de qualquer diretório

import torch  # noqa: E402

from models.resnet import (  # noqa: E402
    STRATEGIES,
    build_resnet18,
    describe_trainable_layers,
    format_trainable_layers,
)
from src.engine import build_config, run_experiment  # noqa: E402
from src.utils import (  # noqa: E402
    get_hardware_info,
    load_json,
    resolve_path,
    save_json,
    set_seed,
    timestamp,
)

SWEEP_ID = "resnet18_same_lr_multiseed_v2"  # marca as rodadas deste protocolo no config.json

# --------------------------------------------------------------------------------------
# Hiperparâmetros (iguais para todas as estratégias, exceto o nº de épocas do scratch)
# --------------------------------------------------------------------------------------
COMMON_HPARAMS = {
    "optimizer": "adamw",      # Adam com weight decay desacoplado (bom padrão p/ fine-tuning)
    "weight_decay": 1e-4,
    "scheduler": "cosine",     # LR decai suavemente até ~0 ao longo das épocas
    "label_smoothing": 0.0,
    "early_stopping_patience": None,  # nº fixo de épocas p/ todas as estratégias
}

DESCRIPTIONS = {
    "frozen": "Backbone ImageNet congelado; treina apenas a FC.",
    "partial": "Backbone ImageNet com layer3 + layer4 + FC treináveis.",
    "full": "Fine-tuning completo a partir dos pesos ImageNet.",
    "scratch": "Mesma ResNet18 treinada do zero (sem ImageNet).",
}

DEFAULT_LRS = (1e-4,)
DEFAULT_SEEDS = (42, 123, 2025)
DEFAULT_EPOCHS, DEFAULT_SCRATCH_EPOCHS = 30, 50

# LR diferencial (--diff-lr, só em "full"): cabeça nova com LR 10x maior que o backbone.
DIFF_LR_HEAD_FACTOR = 10.0

SMOKE_SUBSET, SMOKE_EPOCHS = 2000, 2
EXPECTED_ARTIFACTS = ("config.json", "metrics.json", "model_summary.txt",
                      "learning_curves.png", "confusion_matrix.png")
MANIFEST_PATH = "results/summary/resnet18_sweep_manifest.json"


# --------------------------------------------------------------------------------------
# Construção do config
# --------------------------------------------------------------------------------------
def lr_tag(lr: float) -> str:
    """1e-4 -> '1e-04' (nome de pasta estável e legível)."""
    return f"{lr:.0e}"


def experiment_name(strategy: str, lr: float, seed: int, img_size: int, diff_lr: bool,
                    smoke: bool) -> str:
    """Ex.: resnet18_full_lr1e-04_seed42_128 (o engine adiciona o prefixo 'p3_')."""
    variant = f"{strategy}_difflr" if diff_lr else strategy
    name = f"resnet18_{variant}_lr{lr_tag(lr)}_seed{seed}"
    return f"smoke_{name}" if smoke else f"{name}_{img_size}"


def epochs_for(strategy: str, args: argparse.Namespace) -> int:
    if args.smoke_test:
        return SMOKE_EPOCHS
    return args.scratch_epochs if strategy == "scratch" else args.epochs


def make_config(strategy: str, lr: float, seed: int, args: argparse.Namespace) -> dict:
    """Monta o config do experimento (salvo integralmente em config.json pelo engine)."""
    diff_lr = args.diff_lr and strategy == "full"
    description = DESCRIPTIONS[strategy]
    if diff_lr:
        description += f" LR diferencial: backbone {lr:g}, FC {lr * DIFF_LR_HEAD_FACTOR:g}."

    # Descrição das camadas treináveis (sem download de pesos: só depende da estratégia).
    trainable_layers = describe_trainable_layers(build_resnet18(strategy=strategy,
                                                                pretrained=False))
    return {
        "experiment_name": experiment_name(strategy, lr, seed, args.img_size, diff_lr,
                                           args.smoke_test),
        "author": "p3",  # exigido pelo contrato de src/engine.py (AUTHORS = p1..p4)
        "model_name": f"ResNet18-{strategy}" + ("-difflr" if diff_lr else ""),
        "description": description,
        "smoke_test": args.smoke_test,
        "sweep": SWEEP_ID,
        # Dados (Transfer Learning: normalização do ImageNet e imagens ampliadas)
        "img_size": args.img_size,
        "augment": True,
        "normalization": "imagenet",
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "subset_size": SMOKE_SUBSET if args.smoke_test else None,
        # Otimização
        "epochs": epochs_for(strategy, args),
        **COMMON_HPARAMS,
        "lr": lr,
        "amp": args.amp,
        # Reprodutibilidade
        "seed": seed,
        "deterministic": args.deterministic,
        # Metadados de Transfer Learning (registrados para o relatório)
        "strategy": strategy,
        "pretrained_weights": None if strategy == "scratch" else "IMAGENET1K_V1",
        "freeze_bn_stats": True,
        "diff_lr": diff_lr,
        "lr_head": lr * DIFF_LR_HEAD_FACTOR if diff_lr else None,
        "trainable_layers": trainable_layers,
    }


def make_diff_lr_optimizer(model: torch.nn.Module, cfg: dict):
    """AdamW com 2 grupos (backbone / FC) + cosine annealing aplicado a ambos.

    O grupo 0 é o backbone, então o "lr" registrado no histórico (param_groups[0]) corresponde
    a config["lr"].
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
def existing_metrics(config: dict) -> dict | None:
    """metrics.json de uma rodada já concluída com o MESMO config (para --skip-existing)."""
    exp_dir = resolve_path("results") / build_config(config)["experiment_name"]
    if not (exp_dir / "metrics.json").exists() or not (exp_dir / "config.json").exists():
        return None
    saved = load_json(exp_dir / "config.json")
    keys = ("sweep", "strategy", "lr", "seed", "epochs", "img_size", "batch_size", "diff_lr")
    if any(saved.get(k) != config.get(k) for k in keys):
        return None
    metrics = load_json(exp_dir / "metrics.json")
    return metrics if len(metrics["history"]["epoch"]) == config["epochs"] else None


def run_one(strategy: str, lr: float, seed: int, args: argparse.Namespace) -> dict:
    """Treina/valida uma configuração (run_test=False) e retorna o metrics.json resultante."""
    config = make_config(strategy, lr, seed, args)
    if args.skip_existing and (done := existing_metrics(config)) is not None:
        print(f"[resnet18] {done['experiment_name']} já concluído "
              f"(val={100 * done['best_val_acc']:.2f}%) — pulando.")
        return done

    print("\n" + "=" * 88)
    print(f"[resnet18] {config['experiment_name']} | {config['description']}")
    print(f"[resnet18] lr={config['lr']:g}" + (f" (FC {config['lr_head']:g})" if config["diff_lr"] else "")
          + f" | seed={seed} | img_size={config['img_size']} | batch={config['batch_size']} "
          f"| épocas={config['epochs']} | amp={config['amp']}")
    print(format_trainable_layers(config["trainable_layers"]))
    print("=" * 88, flush=True)

    if config["diff_lr"]:
        # Otimizador customizado exige a instância do modelo: fixamos a seed ANTES de criá-lo.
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


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def update_manifest(args: argparse.Namespace, runs: list[dict]) -> None:
    """Registra seeds, LR, épocas, ambiente e o comando usado (reprodutibilidade)."""
    if args.smoke_test:
        return
    path = resolve_path(MANIFEST_PATH)
    manifest = load_json(path) if path.exists() else {"sweep": SWEEP_ID, "runs": {}}
    manifest.update({
        "sweep": SWEEP_ID,
        "updated_at": timestamp(),
        "seeds": sorted(set(manifest.get("seeds", [])) | set(args.seeds)),
        "lrs": sorted(set(manifest.get("lrs", [])) | set(args.lrs)),
        "epochs": {s: (args.scratch_epochs if s == "scratch" else args.epochs) for s in STRATEGIES},
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "amp": args.amp,
        "deterministic": args.deterministic,
        "split": "data/split_indices.json (seed 42, fixo para todas as rodadas)",
        "git_commit": git_commit(),
        "hardware": get_hardware_info(),
        "torch_version": torch.__version__,
        "last_command": " ".join(["python", *sys.argv]),
    })
    for m in runs:
        cfg = load_json(resolve_path("results") / m["experiment_name"] / "config.json")
        manifest["runs"][m["experiment_name"]] = {
            "strategy": cfg["strategy"], "lr": cfg["lr"], "seed": cfg["seed"],
            "epochs": cfg["epochs"], "diff_lr": cfg.get("diff_lr", False),
            "best_val_acc": m["best_val_acc"], "best_epoch": m["best_epoch"],
            "train_time_s": m["training_time"]["total_s"], "finished_at": m["timestamp"],
        }
    save_json(manifest, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-test", action="store_true",
                        help=f"subset de {SMOKE_SUBSET} imagens e {SMOKE_EPOCHS} épocas")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--lrs", nargs="+", type=float, default=list(DEFAULT_LRS),
                        help="LR(s); o MESMO LR é usado por todas as estratégias (padrão: 1e-4)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="épocas das estratégias pré-treinadas")
    parser.add_argument("--scratch-epochs", type=int, default=DEFAULT_SCRATCH_EPOCHS)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction,
                        default=torch.cuda.is_available(),
                        help="mixed precision (padrão: ligado se houver CUDA)")
    parser.add_argument("--deterministic", action="store_true",
                        help="cuDNN determinístico (bit a bit reprodutível, mais lento)")
    parser.add_argument("--diff-lr", action="store_true",
                        help=f"LR diferencial em 'full' (FC = {DIFF_LR_HEAD_FACTOR:g}x o LR)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="pula rodadas já concluídas com o mesmo config (retomar a grade)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[resnet18] PyTorch {torch.__version__} | CUDA disponível: {torch.cuda.is_available()}")
    grid = [(lr, seed, s) for lr in args.lrs for seed in args.seeds for s in args.strategies]
    print(f"[resnet18] Grade: {len(grid)} rodadas | LRs={args.lrs} | seeds={args.seeds} "
          f"| estratégias={args.strategies}")

    results = []
    for i, (lr, seed, strategy) in enumerate(grid, 1):
        print(f"\n[resnet18] ({i}/{len(grid)})", flush=True)
        metrics = run_one(strategy, lr, seed, args)
        if args.smoke_test:
            check_smoke_artifacts(metrics)
        results.append(metrics)
        gc.collect()  # libera o modelo/otimizador da rodada anterior antes da próxima
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        update_manifest(args, [metrics])  # salva a cada rodada (sobrevive a interrupções)

    print("\n[resnet18] Resumo (validação — o teste NÃO foi usado):")
    for m in sorted(results, key=lambda m: m["best_val_acc"], reverse=True):
        print(f"  {m['experiment_name']:<44} best_val_acc={100 * m['best_val_acc']:6.2f}% "
              f"(época {m['best_epoch']}) | treino {m['training_time']['total_s'] / 60:.1f} min")


if __name__ == "__main__":  # obrigatório no Windows (DataLoader com num_workers > 0)
    main()
