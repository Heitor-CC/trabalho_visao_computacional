import sys
sys.path.insert(0, ".")

from src.engine import run_experiment
from models.custom_cnn import CustomCNN

config = {
    "experiment_name": "p2_exp2_profundidade_4blocos",  # Salva em results/p2_exp2_profundidade_4blocos/
    "author": "p2",
    "model_name": "CustomCNN-4Blocos",
    "description": "Experimento 2 (P2): Rede mais profunda com 4 blocos conv (32-64-128-256)",
    "architecture": {
        "filters": [32, 64, 128, 256],  # ALTERAÇÃO: 4 blocos convolucionais
        "convs_per_block": 2,
        "kernel_size": 3,
        "fc_neurons": [256],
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
    "checkpoint_dir": "/content/drive/MyDrive/cv_ckpts",
}

if __name__ == "__main__":
    run_experiment(lambda: CustomCNN.from_config(config), config)