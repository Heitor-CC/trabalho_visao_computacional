"""Dados: download do CIFAR-10, split estratificado fixo 45k/5k, transforms e DataLoaders.

Regra crítica: o conjunto de TESTE só é acessível via `get_test_loader(..., run_test=True)`.
`get_dataloaders()` retorna exclusivamente os loaders de treino e validação.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .utils import load_json, resolve_path, save_json, seed_worker, timestamp

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
NUM_CLASSES = len(CIFAR10_CLASSES)

# Estatísticas por canal calculadas sobre o conjunto de treino do CIFAR-10.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
# Estatísticas do ImageNet (usar com modelos pré-treinados / Transfer Learning).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NORMALIZATIONS = {
    "cifar10": (CIFAR10_MEAN, CIFAR10_STD),
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
}

DEFAULT_ROOT = "data"
DEFAULT_SPLIT_PATH = "data/split_indices.json"
TRAIN_SIZE, VAL_SIZE = 45_000, 5_000


# --------------------------------------------------------------------------------------
# Download e split
# --------------------------------------------------------------------------------------
def _load_cifar10(root: str | Path, train: bool, transform=None) -> datasets.CIFAR10:
    """Carrega o CIFAR-10 (baixa automaticamente na 1ª execução e reaproveita depois)."""
    root = str(resolve_path(root))
    try:  # reaproveita os arquivos locais sem re-verificar o MD5 do .tar.gz a cada chamada
        return datasets.CIFAR10(root=root, train=train, download=False, transform=transform)
    except RuntimeError:  # dataset ausente/corrompido -> baixa e extrai
        return datasets.CIFAR10(root=root, train=train, download=True, transform=transform)


def create_split(
    root: str | Path = DEFAULT_ROOT,
    val_size: int = VAL_SIZE,
    seed: int = 42,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
    force: bool = False,
) -> dict:
    """Gera (uma única vez) o split estratificado treino/validação e salva os índices em JSON.

    Se `split_path` já existir, o arquivo é apenas carregado e validado — garantindo que
    TODOS os integrantes usem exatamente os mesmos índices. Use `force=True` apenas se
    o grupo decidir conscientemente regerar o split.

    Returns:
        dict com as chaves "train" e "val" (listas de índices do conjunto de treino original)
        e metadados (seed, tamanhos, contagem por classe).
    """
    split_path = resolve_path(split_path)
    if split_path.exists() and not force:
        split = load_json(split_path)
        _validate_split(split)
        return split

    targets = np.asarray(_load_cifar10(root, train=True).targets)
    rng = np.random.default_rng(seed)
    val_per_class = val_size // NUM_CLASSES  # 500 imagens por classe

    train_idx, val_idx = [], []
    for c in range(NUM_CLASSES):
        class_idx = np.flatnonzero(targets == c)
        rng.shuffle(class_idx)
        val_idx.extend(class_idx[:val_per_class].tolist())
        train_idx.extend(class_idx[val_per_class:].tolist())

    split = {
        "seed": seed,
        "created_at": timestamp(),
        "method": "estratificado por classe (numpy.random.default_rng)",
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "val_per_class": val_per_class,
        "train": sorted(train_idx),
        "val": sorted(val_idx),
    }
    _validate_split(split)
    save_json(split, split_path)
    print(f"[data] Split estratificado salvo em {split_path} "
          f"({split['train_size']} treino / {split['val_size']} validação)")
    return split


def _validate_split(split: dict) -> None:
    """Checagens de sanidade do split (tamanhos e ausência de interseção)."""
    train, val = set(split["train"]), set(split["val"])
    assert len(train) == len(split["train"]) and len(val) == len(split["val"]), "Índices duplicados"
    assert not train & val, "Treino e validação possuem índices em comum!"
    assert len(train) + len(val) == TRAIN_SIZE + VAL_SIZE, "Split não cobre as 50k imagens"


# --------------------------------------------------------------------------------------
# Transforms
# --------------------------------------------------------------------------------------
def get_transforms(
    img_size: int = 32,
    augment: bool = False,
    normalization: str = "cifar10",
) -> tuple[transforms.Compose, transforms.Compose]:
    """Retorna (train_transform, eval_transform).

    Args:
        img_size: resolução de entrada (32 para CNN própria; 64/128/224 para Transfer Learning).
        augment: se True, aplica RandomCrop com padding + RandomHorizontalFlip no treino.
        normalization: "cifar10" (padrão, CNN própria) ou "imagenet" (pesos pré-treinados).
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization deve ser um de {list(NORMALIZATIONS)}")
    mean, std = NORMALIZATIONS[normalization]

    resize = [transforms.Resize(img_size, antialias=True)] if img_size != 32 else []
    to_tensor = [transforms.ToTensor(), transforms.Normalize(mean, std)]

    train_ops = list(resize)
    if augment:
        train_ops += [
            transforms.RandomCrop(img_size, padding=max(4, img_size // 8),
                                  padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
        ]
    train_tf = transforms.Compose(train_ops + to_tensor)
    eval_tf = transforms.Compose(resize + to_tensor)
    return train_tf, eval_tf


# --------------------------------------------------------------------------------------
# DataLoaders
# --------------------------------------------------------------------------------------
def _stratified_subset(indices: list[int], targets: np.ndarray, size: int, seed: int) -> list[int]:
    """Seleciona `size` índices preservando a proporção das classes (usado no smoke test)."""
    indices = np.asarray(indices)
    rng = np.random.default_rng(seed)
    per_class = max(1, size // NUM_CLASSES)
    chosen = []
    for c in range(NUM_CLASSES):
        cls = indices[targets[indices] == c]
        chosen.extend(rng.choice(cls, size=min(per_class, len(cls)), replace=False).tolist())
    return sorted(chosen)


def _make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def get_dataloaders(
    img_size: int = 32,
    batch_size: int = 128,
    augment: bool = True,
    normalization: str = "cifar10",
    root: str | Path = DEFAULT_ROOT,
    num_workers: int = 2,
    seed: int = 42,
    subset_size: int | None = None,
    split_path: str | Path = DEFAULT_SPLIT_PATH,
) -> dict[str, DataLoader]:
    """Cria os DataLoaders de TREINO e VALIDAÇÃO (o teste NÃO é retornado aqui).

    A validação sempre usa a transformação de avaliação (sem augmentation).

    Args:
        subset_size: se informado, usa um subconjunto estratificado com esse nº de imagens
            no treino (e ~1/9 disso na validação). Útil para smoke tests rápidos.
    """
    # O split é SEMPRE o do arquivo versionado (seed 42); `seed` aqui controla apenas o
    # embaralhamento dos batches e o subset do smoke test.
    split = create_split(root=root, seed=42, split_path=split_path)
    train_tf, eval_tf = get_transforms(img_size, augment, normalization)

    # Duas instâncias do mesmo arquivo de treino, com transforms diferentes.
    train_full = _load_cifar10(root, train=True, transform=train_tf)
    val_full = _load_cifar10(root, train=True, transform=eval_tf)

    train_idx, val_idx = split["train"], split["val"]
    if subset_size:
        targets = np.asarray(train_full.targets)
        train_idx = _stratified_subset(train_idx, targets, subset_size, seed)
        val_idx = _stratified_subset(val_idx, targets, max(NUM_CLASSES, subset_size // 9), seed)

    return {
        "train": _make_loader(Subset(train_full, train_idx), batch_size, True, num_workers, seed),
        "val": _make_loader(Subset(val_full, val_idx), batch_size, False, num_workers, seed),
    }


def get_test_loader(
    img_size: int = 32,
    batch_size: int = 256,
    normalization: str = "cifar10",
    root: str | Path = DEFAULT_ROOT,
    num_workers: int = 2,
    *,
    run_test: bool = False,
) -> DataLoader:
    """Retorna o DataLoader do conjunto de TESTE (10.000 imagens).

    Só deve ser chamado na avaliação FINAL do modelo escolhido pela validação.
    Exige `run_test=True` explícito; caso contrário levanta PermissionError.
    """
    if not run_test:
        raise PermissionError(
            "Acesso ao conjunto de teste bloqueado. Use run_test=True SOMENTE na avaliação "
            "final do modelo selecionado pela validação."
        )
    _, eval_tf = get_transforms(img_size, augment=False, normalization=normalization)
    test_set = _load_cifar10(root, train=False, transform=eval_tf)
    return _make_loader(test_set, batch_size, False, num_workers, seed=0)
