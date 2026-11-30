import sys
sys.path.insert(0, ".")  # Garante acesso à raiz do repositório

from src.engine import run_experiment
from models.custom_cnn import CustomCNN

# Configuração do Baseline padronizado pelo grupo
config = {
    "experiment_name": "baseline",  # Salva automaticamente em results/p2_baseline/
    "author": "p2",
    "model_name": "CustomCNN-baseline",
    "description": "Baseline P2: 3 blocos conv (32-64-128), BN, FC 256, dropout 0.5",
    "architecture": {
        "filters": [32, 64, 128],
        "convs_per_block": 2,
        "kernel_size": 3,
        "fc_neurons": 256,
        "use_batchnorm": True,
        "dropout_rate": 0.5,
    },
    "epochs": 30,
    "batch_size": 128,
    "optimizer": "sgd",
    "lr": 0.01,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "scheduler": "cosine",
    "img_size": 32,
    "augment": True,
    "normalization": "cifar10",
    "checkpoint_dir": "/content/drive/MyDrive/cv_ckpts"  # Opcional: salva pesos no Google Drive
}

# Executa o pipeline completo da Pessoa 1
run_experiment(lambda: CustomCNN.from_config(config), config)