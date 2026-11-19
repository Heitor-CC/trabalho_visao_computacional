"""Consolida os resultados de todos os integrantes em results/summary/.

Varre results/*/ (ignorando results/summary/), lê config.json + metrics.json e gera:
    - summary_table.md   (Markdown)
    - summary_table.tex  (LaTeX/booktabs, pronto para o relatório)
    - summary_table.csv  (para análises extras)
    - comparison_charts.png (acurácia × nº de parâmetros e acurácia × tempo de inferência)

Uso:
    python scripts/consolidate_results.py
    python scripts/consolidate_results.py --include-smoke   # inclui execuções de smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SUMMARY_DIR_NAME = "summary"
AUTHOR_COLORS = {"p1": "tab:blue", "p2": "tab:orange", "p3": "tab:green", "p4": "tab:red"}


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect_results(results_dir: Path = RESULTS_DIR, include_smoke: bool = False) -> list[dict]:
    """Lê todos os experimentos válidos (pastas com config.json e metrics.json)."""
    rows = []
    for exp_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if exp_dir.name == SUMMARY_DIR_NAME:
            continue
        cfg_path, met_path = exp_dir / "config.json", exp_dir / "metrics.json"
        if not (cfg_path.exists() and met_path.exists()):
            print(f"[consolidate] Ignorando {exp_dir.name} (config.json/metrics.json ausente)")
            continue
        cfg, met = _load(cfg_path), _load(met_path)
        if cfg.get("smoke_test") and not include_smoke:
            continue
        test = met.get("test") or {}
        val = met.get("validation") or {}
        rows.append({
            "experiment": met.get("experiment_name", exp_dir.name),
            "author": met.get("author", cfg.get("author", "?")),
            "model": met.get("model_name", cfg.get("model_name", "?")),
            "img_size": cfg.get("img_size"),
            "params_total": met["params"]["total"],
            "params_trainable": met["params"]["trainable"],
            "best_val_acc": met.get("best_val_acc"),
            "test_acc": test.get("accuracy"),
            "epochs": met.get("epochs_run", len(met.get("history", {}).get("epoch", []))),
            "train_time_min": met["training_time"]["total_s"] / 60,
            "epoch_time_s": met["training_time"]["mean_per_epoch_s"],
            "inference_ms_per_image": (test or val).get("inference_time_per_image_ms"),
        })
    rows.sort(key=lambda r: (r["author"], r["experiment"]))
    return rows


# --------------------------------------------------------------------------------------
# Formatação
# --------------------------------------------------------------------------------------
def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.2f}"


def _params(n: int) -> str:
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.1f}k"


def _num(x, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


HEADERS = ["Experimento", "Modelo", "Res.", "Parâm. (total)", "Parâm. (trein.)",
           "Acc. val (%)", "Acc. teste (%)", "Épocas", "Treino (min)", "s/época",
           "Inferência (ms/img)"]


def _row_cells(r: dict) -> list[str]:
    return [r["experiment"], r["model"], str(r["img_size"]), _params(r["params_total"]),
            _params(r["params_trainable"]), _pct(r["best_val_acc"]), _pct(r["test_acc"]),
            str(r["epochs"]), _num(r["train_time_min"], ".1f"), _num(r["epoch_time_s"], ".1f"),
            _num(r["inference_ms_per_image"], ".4f")]


def to_markdown(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(HEADERS) + " |",
             "|" + "|".join(["---"] * 2 + ["---:"] * (len(HEADERS) - 2)) + "|"]
    lines += ["| " + " | ".join(_row_cells(r)) + " |" for r in rows]
    note = ("\n\n*Acc. val = melhor acurácia de validação; Acc. teste só é preenchida para "
            "configurações finais. Inferência medida no conjunto de teste quando disponível, "
            "senão na validação.*\n")
    return "\n".join(lines) + note


_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                  "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}


def _latex_escape(s: str) -> str:
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(s))


def to_latex(rows: list[dict]) -> str:
    cols = ["Experimento", "Modelo", "Parâm.", "Acc. val (\\%)", "Acc. teste (\\%)",
            "Treino (min)", "Infer. (ms/img)"]
    body = []
    for r in rows:
        cells = [_latex_escape(r["experiment"]), _latex_escape(r["model"]),
                 _params(r["params_total"]), _pct(r["best_val_acc"]), _pct(r["test_acc"]),
                 _num(r["train_time_min"], ".1f"), _num(r["inference_ms_per_image"], ".4f")]
        body.append("    " + " & ".join(cells) + r" \\")
    return "\n".join([
        "% Requer \\usepackage{booktabs} no preâmbulo",
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{Comparação dos modelos no CIFAR-10.}",
        r"  \label{tab:comparacao_modelos}",
        r"  \resizebox{\linewidth}{!}{%",
        r"  \begin{tabular}{llrrrrr}",
        r"    \toprule",
        "    " + " & ".join(cols) + r" \\",
        r"    \midrule",
        *body,
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
        "",
    ])


def to_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------------------
# Gráficos
# --------------------------------------------------------------------------------------
def plot_comparison(rows: list[dict], save_path: Path) -> None:
    """Acurácia × nº de parâmetros e acurácia × tempo de inferência (val = ●, teste = ★)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    panels = [("params_total", "Nº de parâmetros (escala log)", True),
              ("inference_ms_per_image", "Tempo de inferência (ms/imagem, escala log)", True)]

    for ax, (x_key, x_label, log_x) in zip(axes, panels):
        for r in rows:
            x = r[x_key]
            if x is None:
                continue
            color = AUTHOR_COLORS.get(r["author"], "gray")
            ax.scatter(x, 100 * r["best_val_acc"], color=color, marker="o", s=60, alpha=0.8)
            if r["test_acc"] is not None:
                ax.scatter(x, 100 * r["test_acc"], color=color, marker="*", s=180,
                           edgecolor="black", linewidth=0.6)
            ax.annotate(r["experiment"], (x, 100 * r["best_val_acc"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
        if log_x:
            ax.set_xscale("log")
        ax.set(xlabel=x_label, ylabel="Acurácia (%)")
        ax.grid(alpha=0.3, which="both")

    axes[0].set_title("Acurácia × Complexidade")
    axes[1].set_title("Acurácia × Custo de inferência")
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", label=a.upper())
               for a, c in AUTHOR_COLORS.items() if any(r["author"] == a for r in rows)]
    handles += [plt.Line2D([], [], color="gray", marker="o", ls="", label="Validação"),
                plt.Line2D([], [], color="gray", marker="*", ls="", markersize=12, label="Teste")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
def consolidate(results_dir: Path = RESULTS_DIR, include_smoke: bool = False) -> list[dict]:
    results_dir = Path(results_dir)
    summary_dir = results_dir / SUMMARY_DIR_NAME
    summary_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_results(results_dir, include_smoke)
    if not rows:
        print("[consolidate] Nenhum experimento encontrado em", results_dir)
        return rows

    (summary_dir / "summary_table.md").write_text(to_markdown(rows), encoding="utf-8")
    (summary_dir / "summary_table.tex").write_text(to_latex(rows), encoding="utf-8")
    to_csv(rows, summary_dir / "summary_table.csv")
    plot_comparison(rows, summary_dir / "comparison_charts.png")
    print(f"[consolidate] {len(rows)} experimento(s) consolidados em {summary_dir}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolida os resultados em results/summary/")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--include-smoke", action="store_true",
                        help="inclui experimentos marcados como smoke_test")
    args = parser.parse_args()
    rows = consolidate(args.results_dir, args.include_smoke)
    sys.exit(0 if rows else 1)


if __name__ == "__main__":
    main()
