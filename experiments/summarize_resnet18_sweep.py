"""Resume as rodadas multi-seed da ResNet18 (protocolo v2 de `run_resnet18.py`).

Agrupa as rodadas por (estratégia, LR), calcula média ± desvio padrão (amostral, n-1) das
métricas de VALIDAÇÃO entre as seeds e grava:
    results/summary/resnet18_sweep_runs.csv      (uma linha por rodada, com a seed)
    results/summary/resnet18_sweep_summary.csv   (uma linha por configuração)
    results/summary/resnet18_sweep_summary.md / .tex
    results/summary/resnet18_sweep_val_curves.png (média ± desvio da val_acc por época)

O conjunto de teste NÃO é usado aqui.

Uso:
    python experiments/summarize_resnet18_sweep.py
"""

from __future__ import annotations

import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import load_json, resolve_path  # noqa: E402

SWEEP_ID = "resnet18_same_lr_multiseed_v2"
STRATEGY_ORDER = ("frozen", "partial", "full", "scratch")
LABELS = {
    "frozen": "Frozen (apenas FC)",
    "partial": "Partial (layer3 + layer4 + FC)",
    "full": "Full (fine-tuning)",
    "scratch": "Scratch (sem ImageNet)",
}


def collect(results_dir: Path) -> list[dict]:
    runs = []
    for exp_dir in sorted(results_dir.glob("p3_resnet18_*")):
        cfg_p, met_p = exp_dir / "config.json", exp_dir / "metrics.json"
        if not (cfg_p.exists() and met_p.exists()):
            continue
        cfg, met = load_json(cfg_p), load_json(met_p)
        if cfg.get("sweep") != SWEEP_ID or cfg.get("smoke_test") or cfg.get("diff_lr"):
            continue
        h = met["history"]
        runs.append({
            "experiment": exp_dir.name, "strategy": cfg["strategy"], "lr": cfg["lr"],
            "seed": cfg["seed"], "epochs": cfg["epochs"],
            "params_trainable": met["params"]["trainable"],
            "best_val_acc": met["best_val_acc"], "best_epoch": met["best_epoch"],
            "final_val_acc": h["val_acc"][-1], "final_train_acc": h["train_acc"][-1],
            "val_loss": met["validation"]["loss"],
            "train_time_min": met["training_time"]["total_s"] / 60,
            "val_acc_curve": h["val_acc"],
        })
    return runs


def mean_std(values: list[float]) -> tuple[float, float]:
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def aggregate(runs: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        groups[(r["strategy"], r["lr"])].append(r)
    rows = []
    for (strategy, lr), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["seed"])
        acc_m, acc_s = mean_std([100 * r["best_val_acc"] for r in rs])
        fin_m, fin_s = mean_std([100 * r["final_val_acc"] for r in rs])
        rows.append({
            "strategy": strategy, "lr": lr, "n_seeds": len(rs),
            "seeds": " ".join(str(r["seed"]) for r in rs), "epochs": rs[0]["epochs"],
            "params_trainable": rs[0]["params_trainable"],
            "best_val_acc_mean": acc_m, "best_val_acc_std": acc_s,
            "best_val_acc_min": 100 * min(r["best_val_acc"] for r in rs),
            "best_val_acc_max": 100 * max(r["best_val_acc"] for r in rs),
            "final_val_acc_mean": fin_m, "final_val_acc_std": fin_s,
            "final_train_acc_mean": 100 * st.mean(r["final_train_acc"] for r in rs),
            "best_epoch_mean": st.mean(r["best_epoch"] for r in rs),
            "train_time_min_mean": st.mean(r["train_time_min"] for r in rs),
            "_runs": rs,
        })
    return sorted(rows, key=lambda r: (STRATEGY_ORDER.index(r["strategy"]), r["lr"]))


def fmt_params(n: int) -> str:
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.1f}k"


def write_outputs(runs: list[dict], rows: list[dict], out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_keys = [k for k in runs[0] if k != "val_acc_curve"]
    with open(out_dir / "resnet18_sweep_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=run_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(runs, key=lambda r: (STRATEGY_ORDER.index(r["strategy"]), r["lr"], r["seed"])))
    row_keys = [k for k in rows[0] if not k.startswith("_")]
    with open(out_dir / "resnet18_sweep_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    best = max(rows, key=lambda r: r["best_val_acc_mean"])
    md = ["| Estratégia | LR | Épocas | Parâm. trein. | Acc. val (%) média ± dp | min – max | "
          "Acc. treino final (%) | Melhor época (média) | Treino (min/run) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tex = []
    for r in rows:
        acc = f"{r['best_val_acc_mean']:.2f} ± {r['best_val_acc_std']:.2f}"
        if r is best:
            acc = f"**{acc}**"
        md.append(f"| {LABELS[r['strategy']]} | {r['lr']:g} | {r['epochs']} | "
                  f"{fmt_params(r['params_trainable'])} | {acc} | "
                  f"{r['best_val_acc_min']:.2f} – {r['best_val_acc_max']:.2f} | "
                  f"{r['final_train_acc_mean']:.2f} | {r['best_epoch_mean']:.1f} | "
                  f"{r['train_time_min_mean']:.1f} |")
        acc_tex = f"{r['best_val_acc_mean']:.2f} $\\pm$ {r['best_val_acc_std']:.2f}"
        if r is best:
            acc_tex = f"\\textbf{{{acc_tex}}}"
        params_tex = fmt_params(r["params_trainable"]).replace("M", "\\,M").replace("k", "\\,k")
        tex.append(f"    {LABELS[r['strategy']]} & {r['lr']:g} & {r['epochs']} & {params_tex} & "
                   f"{acc_tex} & {r['train_time_min_mean']:.1f} \\\\")
    seeds = sorted({r["seed"] for r in runs})
    note = (f"\n*Acurácia de validação (melhor época) — média ± desvio padrão amostral sobre as "
            f"seeds {seeds}. Mesmo LR para todas as estratégias; split treino/val fixo. "
            f"Teste não utilizado.*\n")
    md_text = "\n".join(md) + "\n" + note
    (out_dir / "resnet18_sweep_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "resnet18_sweep_summary.tex").write_text(
        "% Requer \\usepackage{booktabs}\n\\begin{table}[htbp]\n  \\centering\n"
        "  \\caption{ResNet18 no CIFAR-10: estratégias de Transfer Learning com o mesmo LR. "
        f"Acurácia de validação, média $\\pm$ desvio padrão sobre {len(seeds)} seeds "
        f"({', '.join(map(str, seeds))}).}}\n"
        "  \\label{tab:resnet18_sweep}\n  \\begin{tabular}{lrrrrr}\n    \\toprule\n"
        "    Estratégia & LR & Épocas & Parâm. trein. & Acc. val. (\\%) & Treino (min) \\\\\n"
        "    \\midrule\n" + "\n".join(tex) +
        "\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n", encoding="utf-8")
    return md_text


def plot_curves(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    lrs = sorted({r["lr"] for r in rows})
    fig, axes = plt.subplots(1, len(lrs), figsize=(7 * len(lrs), 4.5), sharey=True, squeeze=False)
    colors = dict(zip(STRATEGY_ORDER, ("#4C72B0", "#DD8452", "#55A868", "#C44E52")))
    for ax, lr in zip(axes[0], lrs):
        for r in (r for r in rows if r["lr"] == lr):
            n = min(len(x["val_acc_curve"]) for x in r["_runs"])
            curves = 100 * np.array([x["val_acc_curve"][:n] for x in r["_runs"]])
            mean = curves.mean(0)
            std = curves.std(0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
            ep = np.arange(1, n + 1)
            ax.plot(ep, mean, color=colors[r["strategy"]], label=LABELS[r["strategy"]])
            ax.fill_between(ep, mean - std, mean + std, color=colors[r["strategy"]], alpha=0.2)
        ax.set_title(f"LR = {lr:g}")
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Acurácia de validação (%)")
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("ResNet18 — val_acc média ± dp entre seeds")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    results_dir = resolve_path("results")
    runs = collect(results_dir)
    if not runs:
        sys.exit("[sweep] Nenhuma rodada do protocolo v2 encontrada.")
    rows = aggregate(runs)
    out_dir = results_dir / "summary"
    print(write_outputs(runs, rows, out_dir))
    plot_curves(rows, out_dir / "resnet18_sweep_val_curves.png")
    incomplete = [f"{r['strategy']}@{r['lr']:g} ({r['n_seeds']} seeds)" for r in rows if r["n_seeds"] < 3]
    if incomplete:
        print(f"[sweep] Atenção: configurações incompletas: {incomplete}")
    print(f"[sweep] {len(runs)} rodadas | saídas em {out_dir}")


if __name__ == "__main__":
    main()
