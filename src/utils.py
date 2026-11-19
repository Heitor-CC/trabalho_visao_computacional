"""Utilitários gerais: seeds, dispositivo, metadados de ambiente e I/O JSON."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Raiz do repositório (pasta que contém src/). Usada para resolver caminhos relativos
# de forma independente do diretório de onde o script é executado.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(path: str | Path) -> Path:
    """Resolve caminhos relativos em relação à raiz do projeto (absolutos ficam intactos)."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


# --------------------------------------------------------------------------------------
# Reprodutibilidade
# --------------------------------------------------------------------------------------
def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fixa as seeds de `random`, `numpy` e `torch` (CPU e CUDA).

    Args:
        seed: valor da seed.
        deterministic: se True, força algoritmos determinísticos do cuDNN
            (resultados bit a bit iguais, porém treino mais lento). Se False,
            habilita `cudnn.benchmark` para maior velocidade.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 (assinatura exigida pelo DataLoader)
    """Inicializa seeds de cada worker do DataLoader a partir da seed do processo principal."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------------------
# Dispositivo e ambiente
# --------------------------------------------------------------------------------------
def get_device(preferred: str | None = None) -> torch.device:
    """Retorna o dispositivo a ser usado ("cuda" se disponível, senão "cpu").

    Args:
        preferred: força um dispositivo específico (ex.: "cpu", "cuda", "cuda:1").
    """
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def detect_runtime() -> str:
    """Identifica o ambiente de execução: 'colab', 'kaggle' ou 'local'."""
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or "KAGGLE_URL_BASE" in os.environ:
        return "kaggle"
    return "local"


def get_hardware_info() -> dict[str, Any]:
    """Coleta metadados de hardware/software para o relatório (seção Materiais e Métodos)."""
    import torchvision  # import local para não pesar no import do módulo

    info: dict[str, Any] = {
        "runtime": detect_runtime(),
        "os": f"{platform.system()} {platform.release()}",
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": None,
        "gpu_count": 0,
        "gpu_memory_gb": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            gpu_name=props.name,
            gpu_count=torch.cuda.device_count(),
            gpu_memory_gb=round(props.total_memory / 1024**3, 2),
        )
    return info


# --------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------
def _json_default(obj: Any) -> Any:
    """Converte tipos não serializáveis (numpy, tensores, Path, datetime) para JSON."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (Path, torch.device)):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat(timespec="seconds")
    raise TypeError(f"Objeto do tipo {type(obj).__name__} não é serializável em JSON")


def save_json(obj: dict, path: str | Path) -> None:
    """Salva um dicionário em JSON (indentado, UTF-8), criando as pastas necessárias."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path: str | Path) -> dict:
    """Carrega um arquivo JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_experiment_dir(name: str, output_dir: str | Path = "results") -> Path:
    """Cria (se necessário) e retorna a pasta `<output_dir>/<name>/`."""
    exp_dir = resolve_path(output_dir) / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def timestamp() -> str:
    """Timestamp ISO (segundos) do momento atual."""
    return datetime.now().isoformat(timespec="seconds")

