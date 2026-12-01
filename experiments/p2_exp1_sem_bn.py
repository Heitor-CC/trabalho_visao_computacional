import sys
sys.path.insert(0, ".")  # Garante acesso à raiz do repositório

from src.engine import run_experiment
from models.custom_cnn import CustomCNN

config = {
    "experiment_name": "p2_exp1_sem_bn",  # Salva em results/p2_exp1_sem_bn/
    "author": "p2",
    "model_name": "CustomCNN-SemBatchNorm",
    "description": "Experimento 1 (P2): Remoção do Batch Normalization (sem BN)",
    "architecture": {
        "filters": [32, 64, 128],
        "convs_per_block": 2,
        "kernel_size": 3,
        "fc_neurons": [256],
        "use_batchnorm": False,  # ALTERAÇÃO: Desligado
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