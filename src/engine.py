"""Contrato comum de treino e avaliação.

Interfaces principais (usadas por TODOS os integrantes):
    - train(model, config)             -> loop treino/validação + melhor checkpoint + tempos
    - evaluate(model, loader, device)  -> acurácia, loss, matriz de confusão e tempo de inferência
    - run_experiment(model, config)    -> orquestra tudo e grava results/<exp>/ (JSON + PNGs)
    - evaluate_test_from_checkpoint(...) -> avaliação FINAL no teste (exige run_test=True)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from .data import CIFAR10_CLASSES, NUM_CLASSES, get_dataloaders, get_test_loader
from .metrics import (
    Timer,
    confusion_matrix,
    count_parameters,
    normalize_confusion_matrix,
    per_class_metrics,
)
from .plots import plot_confusion_matrix, plot_learning_curves
from .utils import (
    get_device,
    get_hardware_info,
    load_json,
    make_experiment_dir,
    resolve_path,
    save_json,
    set_seed,
    timestamp,
)

# Valores padrão do config. Qualquer chave pode ser sobrescrita pelo integrante.
DEFAULT_CONFIG: dict = {
    "experiment_name": "unnamed",
    "author": "p1",                 # p1 | p2 | p3 | p4 -> prefixo da pasta em results/
    "model_name": "model",
    "description": "",
    "smoke_test": False,            # True = execução de teste rápido (ignorada na consolidação)
    # Dados
    "img_size": 32,
    "augment": True,
    "normalization": "cifar10",     # "cifar10" (CNN própria) | "imagenet" (Transfer Learning)
    "batch_size": 128,
    "eval_batch_size": 256,
    "num_workers": 2,
    "subset_size": None,            # nº de imagens de treino (smoke test); None = 45k completas
    # Otimização
    "loss": "CrossEntropyLoss",
    "epochs": 30,
    "optimizer": "sgd",             # sgd | adam | adamw
    "lr": 0.01,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 5e-4,
    "scheduler": "cosine",          # cosine | step | plateau | none
    "step_size": 10,                # (scheduler="step")
    "gamma": 0.1,                   # (scheduler="step"/"plateau")
    "label_smoothing": 0.0,
    "early_stopping_patience": None,  # nº de épocas sem melhora na val_acc; None = desativado
    "amp": False,                   # mixed precision (útil em 224px / GPUs pequenas)
    # Reprodutibilidade / sistema
    "seed": 42,
    "deterministic": False,
    "device": None,                 # None = automático (cuda > cpu)
    # Saídas
    "output_dir": "results",
    "checkpoint_dir": "checkpoints",  # pode apontar para o Google Drive no Colab
    "save_checkpoint": True,
}

AUTHORS = ("p1", "p2", "p3", "p4")


# --------------------------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------------------------
def build_config(config: dict) -> dict:
    """Mescla o config do usuário com DEFAULT_CONFIG e garante o prefixo do autor no nome."""
    cfg = {**DEFAULT_CONFIG, **config}
    author = str(cfg["author"]).lower()
    if author not in AUTHORS:
        raise ValueError(f"'author' deve ser um de {AUTHORS}, recebido: {author!r}")
    cfg["author"] = author
    name = str(cfg["experiment_name"])
    if not name.startswith(f"{author}_"):
        name = f"{author}_{name}"
    cfg["experiment_name"] = name
    return cfg


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Cria o otimizador apenas com os parâmetros treináveis (respeita camadas congeladas)."""
    params = [p for p in model.parameters() if p.requires_grad]
    name = cfg["optimizer"].lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"],
                               nesterov=cfg["nesterov"] and cfg["momentum"] > 0,
                               weight_decay=cfg["weight_decay"])
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    raise ValueError(f"Otimizador desconhecido: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    """Cria o scheduler de learning rate (ou None)."""
    name = (cfg["scheduler"] or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg["step_size"],
                                               gamma=cfg["gamma"])
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                          factor=cfg["gamma"], patience=3)
    if name == "none":
        return None
    raise ValueError(f"Scheduler desconhecido: {name}")


def checkpoint_path_for(cfg: dict) -> Path:
    """Caminho do melhor checkpoint: <checkpoint_dir>/<experiment_name>/best.pt."""
    return resolve_path(cfg["checkpoint_dir"]) / cfg["experiment_name"] / "best.pt"


def extract_architecture_info(model: nn.Module) -> dict:
    """Extrai metadados arquiteturais do modelo para registro automático em config.json.

    Usa `model.get_architecture_config()` quando disponível (ex.: CustomCNN); caso contrário,
    inspeciona automaticamente os módulos PyTorch do modelo.
    """
    if hasattr(model, "get_architecture_config") and callable(model.get_architecture_config):
        return model.get_architecture_config()

    convs, fcs, pools, acts, dropouts = [], [], [], [], []
    num_bn = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            convs.append((m.out_channels, m.kernel_size[0] if m.kernel_size[0] == m.kernel_size[1]
                          else list(m.kernel_size)))
        elif isinstance(m, nn.Linear):
            fcs.append(m.out_features)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            num_bn += 1
        elif isinstance(m, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
            k = getattr(m, "kernel_size", getattr(m, "output_size", None))
            pools.append(f"{type(m).__name__}({k})")
        elif isinstance(m, (nn.ReLU, nn.LeakyReLU, nn.GELU, nn.ELU, nn.SiLU, nn.Hardswish)):
            acts.append(type(m).__name__)
        elif isinstance(m, (nn.Dropout, nn.Dropout2d)):
            dropouts.append(round(float(m.p), 4))

    params = count_parameters(model)
    return {
        "model_type": type(model).__name__,
        "num_conv_layers": len(convs),
        "num_fc_layers": len(fcs),
        "total_parametric_layers": len(convs) + len(fcs),
        "filters_per_conv_layer": [c[0] for c in convs],
        "kernel_sizes": sorted({c[1] for c in convs}, key=str),
        "activations": sorted(set(acts)),
        "pooling": sorted(set(pools)),
        "num_pooling_layers": len(pools),
        "use_batchnorm": num_bn > 0,
        "num_batchnorm_layers": num_bn,
        "dropout_rates": sorted(set(dropouts)),
        "fc_layers_neurons": fcs,
        "total_parameters": params["total"],
        "trainable_parameters": params["trainable"],
    }


# --------------------------------------------------------------------------------------
# Avaliação
# --------------------------------------------------------------------------------------
@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device | str,
    criterion: nn.Module | None = None,
    class_names: list[str] = CIFAR10_CLASSES,
    warmup_batches: int = 2,
) -> dict:
    """Avalia o modelo em um loader.

    Returns:
        dict com accuracy, loss, confusion_matrix (bruta), confusion_matrix_normalized,
        per_class (precision/recall/F1), inference_time_per_batch_ms,
        inference_time_per_image_ms e num_samples.

    O tempo de inferência mede apenas o forward (dados já na GPU), com sincronização CUDA,
    descartando os primeiros `warmup_batches` (inicialização de kernels/cuDNN).
    """
    device = torch.device(device)
    criterion = criterion or nn.CrossEntropyLoss()
    model.eval().to(device)

    total_loss, all_preds, all_targets = 0.0, [], []
    timed_seconds, timed_batches, timed_images = 0.0, 0, 0

    for i, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with Timer(device) as t:
            outputs = model(images)
        if i >= warmup_batches or len(loader) <= warmup_batches:
            timed_seconds += t.elapsed
            timed_batches += 1
            timed_images += images.size(0)

        total_loss += criterion(outputs.float(), targets).item() * images.size(0)
        all_preds.append(outputs.argmax(dim=1).cpu())
        all_targets.append(targets.cpu())

    preds, targets = torch.cat(all_preds), torch.cat(all_targets)
    n = len(targets)
    cm = confusion_matrix(preds, targets, num_classes=len(class_names))
    return {
        "accuracy": float((preds == targets).float().mean()),
        "loss": total_loss / n,
        "num_samples": n,
        "inference_time_per_batch_ms": 1000 * timed_seconds / max(timed_batches, 1),
        "inference_time_per_image_ms": 1000 * timed_seconds / max(timed_images, 1),
        "inference_batch_size": getattr(loader, "batch_size", None),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": normalize_confusion_matrix(cm).round(4).tolist(),
        "per_class": per_class_metrics(cm, class_names),
    }


# --------------------------------------------------------------------------------------
# Treino
# --------------------------------------------------------------------------------------
def _train_one_epoch(model, loader, criterion, optimizer, device, scaler) -> tuple[float, float]:
    """Uma época de treino. Retorna (loss médio, acurácia)."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            outputs = model(images)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        seen += images.size(0)
    return total_loss / seen, correct / seen


def train(
    model: nn.Module,
    config: dict,
    loaders: dict | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
) -> dict:
    """Executa o loop de treino/validação.

    Args:
        model: modelo PyTorch (saída com NUM_CLASSES logits).
        config: hiperparâmetros (ver DEFAULT_CONFIG).
        loaders: dict {"train", "val"} opcional; se None, é criado via get_dataloaders(config).
        optimizer / scheduler: opcionais, para estratégias customizadas (ex.: LR diferencial
            por grupo de camadas no fine-tuning). Se None, são criados a partir do config.

    Returns:
        {"history": {epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time_s},
         "summary": {best_val_acc, best_epoch, epochs_run, training_time, checkpoint_path, params}}
        Ao final, o modelo fica carregado com os pesos da MELHOR época (maior val_acc).
    """
    cfg = build_config(config)
    device = get_device(cfg["device"])
    model.to(device)

    if loaders is None:
        loaders = get_dataloaders(
            img_size=cfg["img_size"], batch_size=cfg["batch_size"], augment=cfg["augment"],
            normalization=cfg["normalization"], num_workers=cfg["num_workers"],
            seed=cfg["seed"], subset_size=cfg["subset_size"],
        )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = optimizer or build_optimizer(model, cfg)
    if scheduler is None:
        scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=bool(cfg["amp"]) and device.type == "cuda")

    ckpt_path = checkpoint_path_for(cfg)
    history = {k: [] for k in
               ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_s")}
    best_val_acc, best_epoch, best_state = -1.0, 0, None
    epochs_without_improvement = 0

    print(f"[train] {cfg['experiment_name']} | device={device} | "
          f"treino={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)} | "
          f"épocas={cfg['epochs']}")

    with Timer(device) as total_timer:
        for epoch in range(1, cfg["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            with Timer(device) as epoch_timer:
                train_loss, train_acc = _train_one_epoch(
                    model, loaders["train"], criterion, optimizer, device, scaler)
                val = evaluate(model, loaders["val"], device, criterion)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val["accuracy"])
            elif scheduler is not None:
                scheduler.step()

            for key, value in zip(history, (epoch, train_loss, train_acc, val["loss"],
                                            val["accuracy"], lr, epoch_timer.elapsed)):
                history[key].append(value)

            improved = val["accuracy"] > best_val_acc
            if improved:
                best_val_acc, best_epoch = val["accuracy"], epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
                if cfg["save_checkpoint"]:
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"model_state_dict": best_state, "epoch": epoch,
                                "val_acc": best_val_acc, "config": cfg}, ckpt_path)
            else:
                epochs_without_improvement += 1

            print(f"  época {epoch:3d}/{cfg['epochs']} | lr {lr:.2e} | "
                  f"treino loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val['loss']:.4f} acc {val['accuracy']:.4f} | "
                  f"{epoch_timer.elapsed:.1f}s{' *' if improved else ''}")

            patience = cfg["early_stopping_patience"]
            if patience and epochs_without_improvement >= patience:
                print(f"[train] Early stopping na época {epoch} (paciência={patience}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    epochs_run = len(history["epoch"])
    summary = {
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "training_time": {
            "total_s": total_timer.elapsed,
            "mean_per_epoch_s": sum(history["epoch_time_s"]) / max(epochs_run, 1),
        },
        "checkpoint_path": str(ckpt_path) if cfg["save_checkpoint"] else None,
        "params": count_parameters(model),
    }
    print(f"[train] Melhor val_acc={best_val_acc:.4f} (época {best_epoch}) | "
          f"tempo total {total_timer.elapsed:.1f}s")
    return {"history": history, "summary": summary}


# --------------------------------------------------------------------------------------
# Orquestração de experimentos
# --------------------------------------------------------------------------------------
def run_experiment(
    model: nn.Module | Callable[[], nn.Module],
    config: dict,
    run_test: bool = False,
    loaders: dict | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
) -> dict:
    """Executa um experimento completo e grava os artefatos em <output_dir>/<experiment_name>/.

    Gera: config.json, metrics.json, model_summary.txt, learning_curves.png,
    confusion_matrix.png (validação) e, se run_test=True, confusion_matrix_test.png.

    Args:
        model: instância do modelo OU uma função sem argumentos que o constrói. Passar a
            função é recomendado: a seed é fixada ANTES da inicialização dos pesos.
        run_test: avalia também no conjunto de teste. Use APENAS na configuração final
            escolhida pela validação (alternativa: evaluate_test_from_checkpoint).
    """
    cfg = build_config(config)
    set_seed(cfg["seed"], cfg["deterministic"])
    if not isinstance(model, nn.Module):
        model = model()
    if optimizer is None and scheduler is not None:
        raise ValueError("Para passar um scheduler customizado, passe também o optimizer.")

    exp_dir = make_experiment_dir(cfg["experiment_name"], cfg["output_dir"])
    params = count_parameters(model)
    architecture = extract_architecture_info(model)
    save_json({**cfg, "architecture": architecture, "params": params, "hardware": get_hardware_info(),
               "created_at": timestamp()}, exp_dir / "config.json")
    (exp_dir / "model_summary.txt").write_text(
        f"{model}\n\nParâmetros totais: {params['total']:,}\n"
        f"Parâmetros treináveis: {params['trainable']:,}\n", encoding="utf-8")

    result = train(model, cfg, loaders=loaders, optimizer=optimizer, scheduler=scheduler)
    device = get_device(cfg["device"])

    # Avaliação final na validação com os pesos da melhor época.
    if loaders is None:
        val_loader = get_dataloaders(
            img_size=cfg["img_size"], batch_size=cfg["eval_batch_size"], augment=False,
            normalization=cfg["normalization"], num_workers=cfg["num_workers"],
            seed=cfg["seed"], subset_size=cfg["subset_size"])["val"]
    else:
        val_loader = loaders["val"]
    val_eval = evaluate(model, val_loader, device)

    summary = result["summary"]
    metrics = {
        "experiment_name": cfg["experiment_name"],
        "model_name": cfg["model_name"],
        "author": cfg["author"],
        "params": summary["params"],
        "history": result["history"],
        "best_val_acc": summary["best_val_acc"],
        "best_epoch": summary["best_epoch"],
        "epochs_run": summary["epochs_run"],
        "training_time": summary["training_time"],
        "validation": val_eval,
        "test": None,
        "checkpoint_path": summary["checkpoint_path"],
        "timestamp": timestamp(),
    }

    title = f"{cfg['experiment_name']} ({cfg['model_name']})"
    plot_learning_curves(result["history"], exp_dir / "learning_curves.png", title=title)
    plot_confusion_matrix(val_eval["confusion_matrix"], CIFAR10_CLASSES,
                          exp_dir / "confusion_matrix.png", title=f"Validação — {title}")

    if run_test:
        metrics["test"] = _evaluate_test(model, cfg, device, exp_dir, title)

    save_json(metrics, exp_dir / "metrics.json")
    print(f"[run_experiment] Artefatos salvos em {exp_dir}")
    return metrics


def _evaluate_test(model, cfg: dict, device, exp_dir: Path, title: str) -> dict:
    test_loader = get_test_loader(
        img_size=cfg["img_size"], batch_size=cfg["eval_batch_size"],
        normalization=cfg["normalization"], num_workers=cfg["num_workers"], run_test=True)
    test_eval = evaluate(model, test_loader, device)
    plot_confusion_matrix(test_eval["confusion_matrix"], CIFAR10_CLASSES,
                          exp_dir / "confusion_matrix_test.png", title=f"Teste — {title}")
    print(f"[test] Acurácia no teste: {test_eval['accuracy']:.4f}")
    return test_eval


def evaluate_test_from_checkpoint(
    model: nn.Module,
    experiment_dir: str | Path,
    *,
    run_test: bool = False,
    checkpoint_path: str | Path | None = None,
) -> dict:
    """Avaliação FINAL no conjunto de teste de um experimento já treinado.

    Carrega o melhor checkpoint, avalia no teste e ATUALIZA o metrics.json existente
    (chave "test"), gerando confusion_matrix_test.png.

    Args:
        model: instância com a MESMA arquitetura usada no treino.
        experiment_dir: pasta do experimento (ex.: "results/p2_baseline").
        run_test: precisa ser True (proteção contra uso acidental do teste).
        checkpoint_path: sobrescreve o caminho salvo no metrics.json (ex.: Drive no Colab).
    """
    if not run_test:
        raise PermissionError("Passe run_test=True explicitamente para avaliar no teste.")
    exp_dir = resolve_path(experiment_dir)
    cfg = build_config(load_json(exp_dir / "config.json"))
    metrics = load_json(exp_dir / "metrics.json")
    device = get_device(cfg["device"])

    ckpt_path = Path(checkpoint_path or metrics["checkpoint_path"])
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    title = f"{cfg['experiment_name']} ({cfg['model_name']})"
    metrics["test"] = _evaluate_test(model, cfg, device, exp_dir, title)
    metrics["test_evaluated_at"] = timestamp()
    save_json(metrics, exp_dir / "metrics.json")
    return metrics


__all__ = [
    "DEFAULT_CONFIG", "NUM_CLASSES", "build_config", "build_optimizer", "build_scheduler",
    "extract_architecture_info", "train", "evaluate", "run_experiment",
    "evaluate_test_from_checkpoint",
]
