"""Métricas: acurácia, matriz de confusão, métricas por classe, parâmetros e medição de tempo."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Retorna o nº total de parâmetros e o nº de parâmetros treináveis do modelo."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def accuracy(preds, targets) -> float:
    """Acurácia (fração de acertos) entre predições e rótulos verdadeiros."""
    preds, targets = _to_numpy(preds), _to_numpy(targets)
    return float((preds == targets).mean()) if len(targets) else 0.0


def confusion_matrix(preds, targets, num_classes: int = 10) -> np.ndarray:
    """Matriz de confusão com valores brutos: linha = classe real, coluna = classe predita."""
    preds, targets = _to_numpy(preds).astype(int), _to_numpy(targets).astype(int)
    cm = np.bincount(targets * num_classes + preds, minlength=num_classes**2)
    return cm.reshape(num_classes, num_classes)


def normalize_confusion_matrix(cm: np.ndarray) -> np.ndarray:
    """Normaliza por linha (cada linha soma 1 → diagonal = recall/acurácia da classe)."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)


def per_class_metrics(cm: np.ndarray, class_names: list[str]) -> dict[str, dict[str, float]]:
    """Precision, recall (= acurácia da classe), F1 e suporte por classe a partir da matriz."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        name: {
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }


class Timer:
    """Context manager para medir tempo de parede, sincronizando a GPU (medição correta em CUDA).

    Exemplo:
        with Timer(device) as t:
            model(x)
        print(t.elapsed)  # segundos
    """

    def __init__(self, device: torch.device | str | None = None):
        self.cuda = torch.device(device).type == "cuda" if device is not None else False
        self.elapsed = 0.0

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    def __enter__(self) -> "Timer":
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self._sync()
        self.elapsed = time.perf_counter() - self._start

