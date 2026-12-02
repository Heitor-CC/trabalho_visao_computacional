"""Seleção do melhor modelo ResNet18 pela VALIDAÇÃO e avaliação final no TESTE.

1. Lê results/p3_resnet18_*/ (ignora p3_smoke_*) e imprime uma tabela ordenada por best_val_acc.
2. Identifica a configuração vencedora (maior acurácia de validação).
3. SOMENTE com --confirm-test: carrega o best.pt do vencedor e o avalia UMA VEZ nas 10.000
   imagens de teste (atualiza metrics.json -> "test" e gera confusion_matrix_test.png).

Uso:
    python experiments/evaluate_best_resnet18.py                  # só a tabela (seguro)
    python experiments/evaluate_best_resnet18.py --confirm-test   # avaliação final no teste
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_json, resolve_path  # noqa: E402

EXPERIMENT_GLOB = "p3_resnet18_*"


def collect_runs(results_dir: Path, img_size: int | None = None) -> list[dict]:
    """Lê config.json + metrics.json de cada rodada oficial da ResNet18."""
    runs = []
    for exp_dir in sorted(results_dir.glob(EXPERIMENT_GLOB)):
        cfg_path, met_path = exp_dir / "config.json", exp_dir / "metrics.json"
        if not (exp_dir.is_dir() and cfg_path.exists() and met_path.exists()):
            continue
        cfg, met = load_json(cfg_path), load_json(met_path)
        # Rodadas do protocolo multi-seed (v2) são resumidas em summarize_resnet18_sweep.py.
        if cfg.get("smoke_test") or cfg.get("sweep") or (img_size and cfg.get("img_size") != img_size):
            continue
        runs.append({
            "dir": exp_dir,
            "name": exp_dir.name,
            "strategy": cfg.get("strategy", "?"),
            "diff_lr": bool(cfg.get("diff_lr")),
            "freeze_bn_stats": cfg.get("freeze_bn_stats", True),
            "img_size": cfg.get("img_size"),
            "params_total": met["params"]["total"],
            "params_trainable": met["params"]["trainable"],
            "best_epoch": met["best_epoch"],
            "epochs_run": met["epochs_run"],
            "best_val_acc": met["best_val_acc"],
            "val_loss": met["validation"]["loss"],
            "train_time_s": met["training_time"]["total_s"],
            "inference_ms": met["validation"]["inference_time_per_image_ms"],
            "test_acc": (met.get("test") or {}).get("accuracy"),
        })
    # Ordena por maior best_val_acc e, em caso de empate exato, menor loss de validação.
    return sorted(runs, key=lambda r: (-r["best_val_acc"], r["val_loss"]))


def print_table(runs: list[dict]) -> None:
    header = (f"{'#':>2}  {'experimento':<30} {'estratégia':<14} {'parâm. total':>13} "
              f"{'treináveis':>12} {'ép.':>7} {'val_acc':>8} {'val_loss':>9} "
              f"{'treino (s)':>11} {'inf. (ms/img)':>14} {'teste':>7}")
    print(header)
    print("-" * len(header))
    for i, r in enumerate(runs, 1):
        strategy = r["strategy"] + ("+difflr" if r["diff_lr"] else "")
        test = "—" if r["test_acc"] is None else f"{100 * r['test_acc']:.2f}%"
        print(f"{i:>2}  {r['name']:<30} {strategy:<14} {r['params_total']:>13,} "
              f"{r['params_trainable']:>12,} {r['best_epoch']:>3}/{r['epochs_run']:<3} "
              f"{100 * r['best_val_acc']:>7.2f}% {r['val_loss']:>9.4f} "
              f"{r['train_time_s']:>11.1f} {r['inference_ms']:>14.4f} {test:>7}")


def evaluate_winner_on_test(best: dict) -> dict:
    """Avaliação FINAL (única) no conjunto de teste a partir do best.pt do vencedor."""
    from models.resnet import build_resnet18  # import tardio: só carrega torch se necessário
    from src.engine import evaluate_test_from_checkpoint

    # Mesma arquitetura do treino; pretrained=False porque os pesos vêm do checkpoint.
    model = build_resnet18(strategy=best["strategy"], freeze_bn_stats=best["freeze_bn_stats"],
                           pretrained=False)
    return evaluate_test_from_checkpoint(model, best["dir"], run_test=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=resolve_path("results"))
    parser.add_argument("--img-size", type=int, default=None,
                        help="considera apenas rodadas com essa resolução")
    parser.add_argument("--confirm-test", action="store_true",
                        help="avalia o vencedor no conjunto de TESTE (fazer uma única vez!)")
    parser.add_argument("--allow-reevaluation", action="store_true",
                        help="permite reavaliar no teste mesmo se já houver resultado de teste")
    args = parser.parse_args()

    runs = collect_runs(args.results_dir, args.img_size)
    if not runs:
        sys.exit(f"[resnet18] Nenhuma rodada oficial encontrada em {args.results_dir}/{EXPERIMENT_GLOB}")

    print("[resnet18] Rodadas da ResNet18 ordenadas pela acurácia de VALIDAÇÃO:\n")
    print_table(runs)
    best = runs[0]
    print(f"\n[resnet18] Vencedor pela validação: {best['name']} "
          f"(best_val_acc={100 * best['best_val_acc']:.2f}%, "
          f"val_loss={best['val_loss']:.4f}, época {best['best_epoch']})")

    if not args.confirm_test:
        print("[resnet18] Teste NÃO avaliado. Rode com --confirm-test para a avaliação final (única).")
        return

    already_tested = [r["name"] for r in runs if r["test_acc"] is not None]
    if already_tested and not args.allow_reevaluation:
        sys.exit(f"[resnet18] O teste já foi avaliado em {already_tested}. Para preservar o protocolo "
                 "(teste usado uma única vez), a reavaliação foi bloqueada. "
                 "Use --allow-reevaluation apenas se souber o que está fazendo.")

    metrics = evaluate_winner_on_test(best)
    test = metrics["test"]
    assert (best["dir"] / "confusion_matrix_test.png").exists()
    print(f"[resnet18] TESTE ({test['num_samples']} imagens): acurácia={100 * test['accuracy']:.2f}% "
          f"| loss={test['loss']:.4f} | inferência={test['inference_time_per_image_ms']:.4f} ms/img")
    print(f"[resnet18] metrics.json atualizado e confusion_matrix_test.png gerado em {best['dir']}")


if __name__ == "__main__":
    main()
