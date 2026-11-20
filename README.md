# Trabalho Prático — Visão Computacional (CIFAR-10, PyTorch)

UFJF · Departamento de Ciência da Computação · Grupo de 4 integrantes.

Repositório com a **infraestrutura comum** (Pessoa 1) usada por todos para treinar e avaliar
modelos no CIFAR-10 com protocolo único: mesmo split, mesmas métricas, mesmo formato de saída.

## Estrutura

```
├── data/
│   ├── split_indices.json        # VERSIONADO: índices fixos do split 45k/5k (seed 42)
│   └── cifar-10-batches-py/      # ignorado no Git (baixado automaticamente)
├── src/                          # Infraestrutura comum (NÃO alterar sem combinar com o grupo)
│   ├── data.py                   # split estratificado, transforms, dataloaders
│   ├── engine.py                 # train(), evaluate(), run_experiment(), evaluate_test_from_checkpoint()
│   ├── metrics.py                # acurácia, matriz de confusão, nº de parâmetros, Timer
│   ├── plots.py                  # curvas de aprendizado e matriz de confusão
│   └── utils.py                  # seeds, device, metadados de hardware, I/O JSON
├── models/                       # Arquiteturas (cada integrante edita o seu arquivo)
│   ├── custom_cnn.py             # CNN própria (P1/P2)
│   ├── resnet.py                 # Transfer Learning 1 (P3)
│   └── densenet.py               # Transfer Learning 2 (P4)
├── experiments/                  # Scripts/notebooks de execução (prefixo p1_..p4_)
├── results/                      # Saídas versionadas: results/<pX_experimento>/ + summary/
├── checkpoints/                  # Pesos .pt (ignorado no Git)
└── scripts/consolidate_results.py
```

## Instalação

**Local (GPU CUDA):** instale o PyTorch com CUDA pelo [site oficial](https://pytorch.org/get-started/locally/) e depois:

```bash
pip install -r requirements.txt
```

**Google Colab / Kaggle:**

```python
!git clone <URL_DO_REPOSITORIO> trabalho && %cd trabalho
!pip install -q -r requirements.txt   # torch/torchvision já vêm instalados
```

O CIFAR-10 é baixado automaticamente em `./data/` na primeira execução e reaproveitado nas seguintes.

## Smoke test (validar o ambiente)

```bash
python experiments/example_dummy_cnn.py --smoke-test
```

Treina uma CNN mínima por 2 épocas em um subconjunto e valida todo o pipeline: dataset, split,
treino, `config.json`, `metrics.json`, gráficos, bloqueio do teste, avaliação final e consolidação.
Resultados de smoke test (`results/*smoke*/`) não são versionados.

## Protocolo experimental (regras do grupo)

1. **Split fixo:** `data/split_indices.json` (45.000 treino / 5.000 validação, estratificado, 500
   imagens/classe na validação, seed 42) é gerado **uma única vez** e versionado. Nunca use `force=True`.
2. **Teste isolado:** `get_dataloaders()` retorna apenas `train` e `val`. O teste só é acessível com
   `run_test=True` e deve ser usado **somente** na configuração final escolhida pela validação.
3. **Seleção de modelos** sempre pela acurácia de **validação** (`best_val_acc`).
4. **Normalização:** `"cifar10"` para a CNN própria; `"imagenet"` para Transfer Learning
   (fica registrada no `config.json`).
5. **Resolução:** `img_size=32` para a CNN própria; 64/128 (ou 224) para Transfer Learning.
6. **Hiperparâmetros** mantidos constantes entre experimentos comparáveis; qualquer mudança deve ser
   registrada em `description` no config e justificada no relatório.

## Como adicionar um experimento

### 1. Modelo em `models/`

Crie/edite o arquivo do seu modelo (ex.: `models/custom_cnn.py`). A saída deve ter **10 logits**.

### 2. Script em `experiments/`

Nomeie com seu prefixo, ex.: `experiments/p2_baseline.py` ou `experiments/p3_resnet18.ipynb`:

```python
import sys; sys.path.insert(0, ".")          # rodando da raiz do repositório
from src.engine import run_experiment
from models.custom_cnn import CustomCNN

config = {
    "experiment_name": "baseline",           # pasta final: results/p2_baseline/
    "author": "p2",                          # p1 | p2 | p3 | p4  (prefixo automático)
    "model_name": "CustomCNN-baseline",
    "description": "Baseline: 3 blocos conv (32-64-128), BN, FC 256, dropout 0.5",
    "architecture": {                        # opcional: também pode passar argumentos direto no CustomCNN(...)
        "filters": [32, 64, 128], "convs_per_block": 2, "kernel_size": 3,
        "fc_neurons": [256], "use_batchnorm": True, "dropout_rate": 0.5,
    },
    "epochs": 30, "batch_size": 128,
    "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 5e-4,
    "scheduler": "cosine",
    "img_size": 32, "augment": True, "normalization": "cifar10",
}

if __name__ == "__main__":                   # obrigatório no Windows (num_workers > 0)
    run_experiment(lambda: CustomCNN.from_config(config), config)  # descrição arquitetural salva automaticamente no config.json
```

Para Transfer Learning (P3/P4):

```python
from models.resnet import build_resnet18
config = {"experiment_name": "resnet18_frozen_128", "author": "p3", "model_name": "ResNet18-frozen",
          "img_size": 128, "normalization": "imagenet", "optimizer": "adam", "lr": 1e-3,
          "epochs": 10, "batch_size": 64, "amp": True}
run_experiment(lambda: build_resnet18(strategy="frozen"), config)
```

LR diferencial por camada? Passe seu próprio otimizador/scheduler:
`run_experiment(model, config, optimizer=opt, scheduler=sched)` (nesse caso passe uma instância do modelo).

**No Colab**, salve os checkpoints no Drive: `config["checkpoint_dir"] = "/content/drive/MyDrive/cv_ckpts"`.
Ao final, faça commit apenas da pasta `results/pX_.../` (JSON + PNG).

### 3. Avaliação final no teste (somente o modelo escolhido)

```python
from src.engine import evaluate_test_from_checkpoint
evaluate_test_from_checkpoint(CustomCNN(), "results/p2_baseline", run_test=True)
```

Carrega `best.pt`, avalia nas 10.000 imagens de teste, atualiza `metrics.json` (chave `test`) e
gera `confusion_matrix_test.png`. Alternativa: `run_experiment(..., run_test=True)`.

### 4. Consolidação

```bash
python scripts/consolidate_results.py
```

Gera em `results/summary/`: `summary_table.md`, `summary_table.tex` (requer `\usepackage{booktabs}`),
`summary_table.csv` e `comparison_charts.png`.

## Artefatos por experimento (`results/<pX_nome>/`)

| Arquivo | Conteúdo |
|---|---|
| `config.json` | hiperparâmetros (incl. função de perda), descrição completa da arquitetura (`architecture`), seed, resolução, augmentation, normalização, autor, nº de parâmetros, hardware/software |
| `metrics.json` | histórico por época, melhor val_acc/época, parâmetros, tempos de treino/inferência, avaliação de validação e (se houver) teste |
| `model_summary.txt` | arquitetura impressa e contagem de parâmetros |
| `learning_curves.png` | loss e acurácia (treino × validação) |
| `confusion_matrix.png` | matriz de confusão normalizada (validação) |
| `confusion_matrix_test.png` | matriz de confusão normalizada (teste — só na avaliação final) |

Esquema resumido do `metrics.json`:

```json
{
  "experiment_name": "p2_baseline", "model_name": "...", "author": "p2",
  "params": {"total": 0, "trainable": 0},
  "history": {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "epoch_time_s": []},
  "best_val_acc": 0.0, "best_epoch": 0, "epochs_run": 0,
  "training_time": {"total_s": 0.0, "mean_per_epoch_s": 0.0},
  "validation": {"accuracy": 0.0, "loss": 0.0, "inference_time_per_batch_ms": 0.0,
                 "inference_time_per_image_ms": 0.0, "confusion_matrix": [], "confusion_matrix_normalized": [],
                 "per_class": {}},
  "test": null,
  "checkpoint_path": "checkpoints/p2_baseline/best.pt"
}
```

## Reprodutibilidade

- Seeds fixadas em `random`, `numpy` e `torch` (`set_seed`), inclusive nos workers do DataLoader.
- Para resultados bit a bit idênticos use `"deterministic": True` (treino mais lento).
- Tempos dependem do hardware: compare tempos apenas entre execuções na mesma máquina (o hardware
  usado fica registrado em `config.json` → `hardware`).

## Principais chaves do `config`

Veja `DEFAULT_CONFIG` em [`src/engine.py`](src/engine.py). Destaques: `epochs`, `batch_size`,
`optimizer` (`sgd`/`adam`/`adamw`), `lr`, `weight_decay`, `scheduler` (`cosine`/`step`/`plateau`/`none`),
`label_smoothing`, `early_stopping_patience`, `amp`, `img_size`, `augment`, `normalization`, `seed`,
`num_workers`, `output_dir`, `checkpoint_dir`.

