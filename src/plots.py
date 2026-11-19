"""Gráficos padronizados: curvas de aprendizado e matriz de confusão."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sem interface gráfica (funciona em terminal/Colab/Kaggle)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_learning_curves(history: dict, save_path: str | Path, title: str | None = None) -> None:
    """Plota loss e acurácia (treino × validação) por época e salva em PNG."""
    epochs = history["epoch"]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, history["train_loss"], "o-", label="Treino")
    ax_loss.plot(epochs, history["val_loss"], "s-", label="Validação")
    ax_loss.set(xlabel="Época", ylabel="Loss", title="Loss")

    ax_acc.plot(epochs, np.asarray(history["train_acc"]) * 100, "o-", label="Treino")
    ax_acc.plot(epochs, np.asarray(history["val_acc"]) * 100, "s-", label="Validação")
    ax_acc.set(xlabel="Época", ylabel="Acurácia (%)", title="Acurácia")

    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend()
        if len(epochs) <= 20:
            ax.set_xticks(epochs)
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    _save(fig, save_path)


def plot_confusion_matrix(
    cm,
    class_names: list[str],
    save_path: str | Path,
    normalize: bool = True,
    title: str | None = None,
) -> None:
    """Plota a matriz de confusão (normalizada por linha por padrão) e salva em PNG."""
    cm = np.asarray(cm, dtype=float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n = len(class_names)
    ax.set(xticks=range(n), yticks=range(n), xticklabels=class_names, yticklabels=class_names,
           xlabel="Classe predita", ylabel="Classe real",
           title=title or ("Matriz de confusão (normalizada)" if normalize else "Matriz de confusão"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(n):
        for j in range(n):
            text = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    _save(fig, save_path)


def _save(fig, save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

