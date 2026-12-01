"""Gera figuras vetoriais (.pdf) e tabelas LaTeX da ResNet18 para o relatório.

Lê results/p3_resnet18_*/ (ignora smoke tests) e grava em results/resnet18_report_assets/:
    resnet18_val_comparison.pdf   curvas de acurácia e loss de VALIDAÇÃO por época (todas as estratégias)
    resnet18_best_cm_test.pdf     matriz de confusão normalizada do vencedor no TESTE
    resnet18_summary_table.tex    tabela-resumo (booktabs) das estratégias
    resnet18_per_class_table.tex  precision / recall / F1 por classe do vencedor no TESTE

O vencedor é sempre a rodada com maior best_val_acc (e menor loss de validação em caso de empate),
mesmo critério de evaluate_best_resnet18.py. As saídas que dependem do teste só são geradas depois
de `evaluate_best_resnet18.py --confirm-test`.

Uso:
    python scripts/export_resnet18_report_assets.py
    python scripts/export_resnet18_report_assets.py --img-size 128
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results"
ASSETS_DIR_NAME = "resnet18_report_assets"
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

# Rótulos legíveis e cores fixas por variante (mesma cor em todas as figuras).
LABELS = {
    "frozen": "Frozen (apenas FC)",
    "partial": "Partial (layer4 + FC)",
    "full": "Full (fine-tuning)",
    "full_difflr": "Full + LR diferencial",
    "scratch": "Scratch (sem ImageNet)",
}
COLORS = {"frozen": "tab:blue", "partial": "tab:orange", "full": "tab:green",
          "full_difflr": "tab:olive", "scratch": "tab:red"}
ORDER = list(LABELS)


# --------------------------------------------------------------------------------------
# Leitura
# --------------------------------------------------------------------------------------
def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect_runs(results_dir: Path, img_size: int | None) -> list[dict]:
    """Rodadas oficiais (config.json + metrics.json), ordenadas pela ordem lógica das estratégias."""
    runs = []
    for exp_dir in sorted(results_dir.glob("p3_resnet18_*")):
        if not ((exp_dir / "config.json").exists() and (exp_dir / "metrics.json").exists()):
            continue
        cfg, met = _load(exp_dir / "config.json"), _load(exp_dir / "metrics.json")
        if cfg.get("smoke_test") or (img_size and cfg.get("img_size") != img_size):
            continue
        variant = cfg["strategy"] + ("_difflr" if cfg.get("diff_lr") else "")
        runs.append({"name": exp_dir.name, "variant": variant, "cfg": cfg, "met": met})
    runs.sort(key=lambda r: (ORDER.index(r["variant"]) if r["variant"] in ORDER else 99,
                             r["cfg"].get("img_size", 0)))
    return runs


def _label(run: dict, show_size: bool) -> str:
    label = LABELS.get(run["variant"], run["variant"])
    return f"{label} [{run['cfg']['img_size']}px]" if show_size else label


# --------------------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------------------
def plot_val_comparison(runs: list[dict], path: Path, show_size: bool) -> None:
    """Acurácia e loss de validação por época, uma curva por estratégia (PDF vetorial)."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in runs:
        h = r["met"]["history"]
        kw = {"color": COLORS.get(r["variant"]), "label": _label(r, show_size), "lw": 1.6}
        ax_acc.plot(h["epoch"], [100 * a for a in h["val_acc"]], **kw)
        ax_loss.plot(h["epoch"], h["val_loss"], **kw)
        # marca a melhor época (a usada como modelo final)
        best = r["met"]["best_epoch"]
        ax_acc.plot(best, 100 * r["met"]["best_val_acc"], "o", ms=4, color=kw["color"])
    ax_acc.set(xlabel="Época", ylabel="Acurácia de validação (%)", title="Acurácia (validação)")
    ax_loss.set(xlabel="Época", ylabel="Loss de validação (entropia cruzada)",
                title="Loss (validação)")
    for ax in (ax_acc, ax_loss):
        ax.grid(alpha=0.3)
    handles, labels = ax_acc.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False,
               fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, bbox_inches="tight")  # extensão .pdf -> saída vetorial
    plt.close(fig)


def plot_confusion_matrix_vector(cm, path: Path, title: str) -> None:
    """Matriz de confusão normalizada por linha (diagonal = recall) 100% vetorial.

    Usa `pcolormesh` (retângulos vetoriais) em vez de `imshow`, que embutiria um bitmap no PDF.
    """
    cm = np.asarray(cm, dtype=float)
    cm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    n = len(CIFAR10_CLASSES)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    mesh = ax.pcolormesh(cm, cmap="Blues", vmin=0, vmax=1, edgecolors="white", linewidth=0.5)
    fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=np.arange(n) + 0.5, yticks=np.arange(n) + 0.5,
           xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
           xlabel="Classe predita", ylabel="Classe real", title=title)
    ax.invert_yaxis()  # classe 0 no topo, como na convenção usual
    ax.set_aspect("equal")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(n):
        for j in range(n):
            ax.text(j + 0.5, i + 0.5, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Tabelas LaTeX
# --------------------------------------------------------------------------------------
_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                  "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}


def _latex_escape(s: str) -> str:
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(s))


def _fmt_params(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.2f}\\,M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}\\,k"
    return str(n)


def summary_table(runs: list[dict], winner: dict, show_size: bool) -> str:
    """Tabela-resumo: estratégia, parâm. treináveis, acc val/teste, tempos (booktabs)."""
    rows = []
    for r in runs:
        met = r["met"]
        is_winner = r is winner
        val = f"{100 * met['best_val_acc']:.2f}"
        test = met.get("test")
        test_cell = f"{100 * test['accuracy']:.2f}" if (is_winner and test) else "---"
        if is_winner:
            val, test_cell = f"\\textbf{{{val}}}", (f"\\textbf{{{test_cell}}}"
                                                     if test_cell != "---" else test_cell)
        cells = [_latex_escape(_label(r, show_size)), _fmt_params(met["params"]["trainable"]),
                 val, test_cell,
                 f"{met['training_time']['total_s']:.0f}",
                 f"{met['validation']['inference_time_per_image_ms']:.3f}"]
        rows.append("    " + " & ".join(cells) + r" \\")

    return "\n".join([
        r"% Requer \usepackage{booktabs} no preâmbulo",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{ResNet18 no CIFAR-10: estratégias de Transfer Learning. A acurácia de teste",
        r"  é reportada apenas para a configuração escolhida pela validação (em negrito).",
        r"  Inferência medida no conjunto de validação.}",
        r"  \label{tab:resnet18_estrategias}",
        r"  \begin{tabular}{lrrrrr}",
        r"    \toprule",
        r"    Estratégia & Parâm. treináveis & Acc. val. (\%) & Acc. teste (\%) & "
        r"Treino (s) & Inferência (ms/img) \\",
        r"    \midrule",
        *rows,
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


def per_class_table(winner: dict, show_size: bool) -> str:
    """Precision/recall/F1 por classe (teste). Negrito = maior F1, itálico = menor F1."""
    per_class = winner["met"]["test"]["per_class"]
    f1 = {c: per_class[c]["f1"] for c in CIFAR10_CLASSES}
    max_f1, min_f1 = max(f1.values()), min(f1.values())
    best_classes = [c for c in CIFAR10_CLASSES if f1[c] == max_f1]
    worst_classes = [c for c in CIFAR10_CLASSES if f1[c] == min_f1]

    def style(c: str, text: str) -> str:
        return (f"\\textbf{{{text}}}" if c in best_classes
                else f"\\textit{{{text}}}" if c in worst_classes else text)

    rows = []
    for c in CIFAR10_CLASSES:
        m = per_class[c]
        cells = [c, f"{m['precision']:.4f}", f"{m['recall']:.4f}", f"{m['f1']:.4f}",
                 str(m["support"])]
        rows.append("    " + " & ".join(style(c, x) for x in cells) + r" \\")
    macro = {k: sum(per_class[c][k] for c in CIFAR10_CLASSES) / len(CIFAR10_CLASSES)
             for k in ("precision", "recall", "f1")}
    support = sum(per_class[c]["support"] for c in CIFAR10_CLASSES)
    best_str = ", ".join(f"\\textit{{{c}}}" for c in best_classes)
    worst_str = ", ".join(f"\\textit{{{c}}}" for c in worst_classes)

    return "\n".join([
        r"% Requer \usepackage{booktabs} no preâmbulo",
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{Métricas por classe no conjunto de teste --- {_latex_escape(_label(winner, show_size))}.",
        f"  Negrito: maior F1 ({best_str}); itálico: menor F1 ({worst_str}).}}",
        r"  \label{tab:resnet18_por_classe}",
        r"  \begin{tabular}{lrrrr}",
        r"    \toprule",
        r"    Classe & Precision & Recall & F1 & Suporte \\",
        r"    \midrule",
        *rows,
        r"    \midrule",
        f"    Média (macro) & {macro['precision']:.4f} & {macro['recall']:.4f} & "
        f"{macro['f1']:.4f} & {support} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])


# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--img-size", type=int, default=None)
    args = parser.parse_args()

    runs = collect_runs(args.results_dir, args.img_size)
    if not runs:
        sys.exit("[resnet18-assets] Nenhuma rodada oficial p3_resnet18_* encontrada.")
    out = args.results_dir / ASSETS_DIR_NAME
    out.mkdir(parents=True, exist_ok=True)
    show_size = len({r["cfg"]["img_size"] for r in runs}) > 1  # só rotula px se houver mistura
    winner = max(
        runs,
        key=lambda r: (r["met"]["best_val_acc"], -r["met"]["validation"]["loss"]),
    )
    print(f"[resnet18-assets] {len(runs)} rodada(s); vencedor pela validação: {winner['name']}")

    plot_val_comparison(runs, out / "resnet18_val_comparison.pdf", show_size)
    (out / "resnet18_summary_table.tex").write_text(summary_table(runs, winner, show_size),
                                                     encoding="utf-8")
    generated = ["resnet18_val_comparison.pdf", "resnet18_summary_table.tex"]

    test = winner["met"].get("test")
    if test:
        plot_confusion_matrix_vector(test["confusion_matrix"], out / "resnet18_best_cm_test.pdf",
                                     title=f"Teste — {_label(winner, show_size)}")
        (out / "resnet18_per_class_table.tex").write_text(per_class_table(winner, show_size),
                                                           encoding="utf-8")
        generated += ["resnet18_best_cm_test.pdf", "resnet18_per_class_table.tex"]
    else:
        print("[resnet18-assets] AVISO: o vencedor ainda não foi avaliado no teste; matriz de confusão "
              "e tabela por classe NÃO geradas. Rode evaluate_best_resnet18.py --confirm-test.")

    for name in generated:
        print(f"  -> {out / name}")


if __name__ == "__main__":
    main()
