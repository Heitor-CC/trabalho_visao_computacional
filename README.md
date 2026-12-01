# Trabalho Prático — Visão Computacional (CIFAR-10, PyTorch)

UFJF · Departamento de Ciência da Computação · Grupo de 4 integrantes.

Repositório do estudo experimental de classificação de imagens no **CIFAR-10** com CNN própria
e *Transfer Learning* (ResNet18 e MobileNetV2), construído sobre uma infraestrutura comum em
PyTorch que garante o mesmo *split*, mesmas métricas e registro padronizado de artefatos.

## Estrutura do Repositório

```
├── data/
│   ├── split_indices.json          # VERSIONADO: índices fixos do split 45k/5k (seed 42)
│   └── cifar-10-batches-py/        # ignorado no Git (baixado automaticamente)
├── src/                            # Infraestrutura comum (Pessoa 1)
│   ├── data.py                     # split estratificado, transforms, dataloaders
│   ├── engine.py                   # train(), evaluate(), run_experiment(), evaluate_test_from_checkpoint()
│   ├── metrics.py                  # acurácia, matriz de confusão, métricas por classe, nº de parâmetros, Timer
│   ├── plots.py                    # curvas de aprendizado e matriz de confusão
│   └── utils.py                    # seeds, device, metadados de hardware, I/O JSON
├── models/                         # Arquiteturas
│   ├── custom_cnn.py               # CNN própria parametrizável (Pessoas 1 e 2)
│   ├── resnet.py                   # Transfer Learning 1 — ResNet18 (Pessoa 3)
│   ├── mobilenet.py                # Transfer Learning 2 — MobileNetV2 (Pessoa 4)
│   └── densenet.py                 # Esqueleto alternativo (DenseNet121)
├── experiments/                    # Scripts de reprodução por integrante
│   ├── p1_cnn_experiments.py       # P1: variações kernel 5x5 e dropout 0.2 na CustomCNN
│   ├── p2_baseline.py              # P2: baseline oficial da CustomCNN (3 blocos)
│   ├── p2_exp1_sem_bn.py           # P2: ablação sem Batch Normalization
│   ├── p2_exp2_profundidade_4blocos.py  # P2: profundidade aumentada (4 blocos)
│   ├── p2_exp3_profundidade_2blocos.py  # P2: profundidade reduzida (2 blocos)
│   ├── p2_eval_test.py             # P2: avaliação final da melhor CNN própria no teste
│   ├── run_resnet18.py             # P3: estratégias de Transfer Learning na ResNet18
│   ├── evaluate_best_resnet18.py   # P3: seleção pela validação e avaliação única no teste
│   ├── run_mobilenetv2.py          # P4: estratégias de Transfer Learning na MobileNetV2
│   ├── evaluate_best_mobilenetv2.py# P4: seleção pela validação e avaliação única no teste
│   └── example_dummy_cnn.py        # Smoke test da infraestrutura
├── results/                        # Saídas padronizadas (JSON + PNGs versionados)
│   ├── p1_* / p2_* / p3_* / p4_*   # Resultados individuais por experimento
│   ├── resnet18_report_assets/     # Figuras PDF vetoriais e tabelas LaTeX da ResNet18
│   └── summary/                    # Tabelas (.md, .tex, .csv) e gráficos consolidados
├── checkpoints/                    # Pesos .pt (ignorado no Git)
├── scripts/
│   ├── consolidate_results.py      # Consolida todos os results/ em results/summary/
│   └── export_resnet18_report_assets.py
├── report/
│   └── materiais_e_metodos_rascunho.tex
├── requirements.txt
└── README.md
```

## Instalação

**Local (GPU CUDA):** instale o PyTorch com suporte a CUDA pelo [site oficial](https://pytorch.org/get-started/locally/) e instale as demais dependências:

```bash
pip install -r requirements.txt
```

**Google Colab / Kaggle:**

```python
!git clone <URL_DO_REPOSITORIO> trabalho && %cd trabalho
!pip install -q -r requirements.txt   # torch/torchvision já vêm instalados
```

O dataset CIFAR-10 é baixado automaticamente em `./data/` na primeira execução e reaproveitado localmente nas execuções seguintes.

## Protocolo Experimental

1. **Split fixo:** `data/split_indices.json` (45.000 treino / 5.000 validação, estratificado com 500 imagens/classe na validação, `seed=42`) é versionado e compartilhado por todos os experimentos.
2. **Conjunto de teste isolado:** `get_dataloaders()` retorna apenas `train` e `val`. O acesso ao conjunto de teste (10.000 imagens) exige `run_test=True` explícito e é executado **uma única vez** apenas na configuração vencedora de cada família (melhor CNN própria, melhor ResNet18, melhor MobileNetV2).
3. **Critério de seleção:** maior acurácia de validação (`best_val_acc`), com desempate por menor `val_loss`.
4. **Normalização e resolução:**
   - **CNN própria (P1/P2):** `32×32`, normalização `"cifar10"`, `SGD` (`lr=0.01`, `momentum=0.9`, Nesterov, `weight_decay=5e-4`), `CosineAnnealingLR`, 30 épocas, `batch_size=128`, `augment=True`.
   - **Transfer Learning (P3/P4):** `128×128`, normalização `"imagenet"`, `AdamW` (`weight_decay=1e-4`), `CosineAnnealingLR`, 30 épocas, `batch_size=128`, `amp=True`, `freeze_bn_stats=True`, `augment=True`, com taxa de aprendizado ajustada por estratégia (`frozen`: `1e-3`, `partial`: `3e-4`, `full`: `1e-4`, `scratch`: `1e-3`).

## Reprodução dos Experimentos

Execute todos os comandos a partir da **raiz do repositório**.

### Smoke test (validação rápida do ambiente)

```bash
python experiments/example_dummy_cnn.py --smoke-test
```

### Pessoa 2 — CNN própria (Baseline + BatchNorm + Profundidade)

```bash
python experiments/p2_baseline.py
python experiments/p2_exp1_sem_bn.py
python experiments/p2_exp2_profundidade_4blocos.py
python experiments/p2_exp3_profundidade_2blocos.py

# Avaliação final no teste (apenas após escolher a melhor CNN pela validação):
python experiments/p2_eval_test.py
```

### Pessoa 1 — CNN própria (Kernel 5×5 + Dropout 0.2)

```bash
# Roda p1_exp1_kernel5 e p1_exp2_dropout02 com os mesmos hiperparâmetros do baseline;
# só avalia no teste se superar o vencedor atual da Pessoa 2 na validação:
python experiments/p1_cnn_experiments.py
```

### Pessoa 3 — Transfer Learning 1 (ResNet18)

```bash
# 4 estratégias padrão (frozen, partial, full, scratch) + variante full com LR diferencial:
python experiments/run_resnet18.py
python experiments/run_resnet18.py --strategies full --diff-lr

# Conferir ranking pela validação e avaliar o vencedor único no teste:
python experiments/evaluate_best_resnet18.py
python experiments/evaluate_best_resnet18.py --confirm-test

# Exportar figuras vetoriais (.pdf) e tabelas LaTeX da ResNet18:
python scripts/export_resnet18_report_assets.py
```

### Pessoa 4 — Transfer Learning 2 (MobileNetV2)

```bash
# 3 estratégias (frozen, partial, full) seguindo exatamente o protocolo da ResNet18:
python experiments/run_mobilenetv2.py

# Conferir ranking pela validação e avaliar o vencedor único no teste:
python experiments/evaluate_best_mobilenetv2.py
python experiments/evaluate_best_mobilenetv2.py --confirm-test
```

### Consolidação Final (Tabelas e Gráficos Comparativos)

```bash
python scripts/consolidate_results.py
```

Varre todas as subpastas oficiais em `results/` (ignorando `summary/`, pastas sem JSON e execuções `smoke_test`) e gera em `results/summary/`:
- `summary_table.md` (Markdown)
- `summary_table.tex` (LaTeX/booktabs, pronto para o relatório)
- `summary_table.csv`
- `comparison_charts.png` (acurácia × nº de parâmetros e acurácia × tempo de inferência)

## Artefatos por Experimento (`results/<pX_nome>/`)

| Arquivo | Conteúdo |
|---|---|
| `config.json` | hiperparâmetros (incl. função de perda), descrição completa da arquitetura (`architecture`), seed, resolução, augmentation, normalização, autor, nº de parâmetros, hardware/software |
| `metrics.json` | histórico por época, melhor `val_acc`/época, parâmetros, tempos de treino/inferência, avaliação de validação e (se vencedor) teste |
| `model_summary.txt` | arquitetura impressa e contagem de parâmetros |
| `learning_curves.png` | curvas de loss e acurácia (treino × validação) |
| `confusion_matrix.png` | matriz de confusão normalizada (validação) |
| `confusion_matrix_test.png` | matriz de confusão normalizada (teste — gerada apenas no vencedor final) |

## Reprodutibilidade

- Seeds fixadas globalmente em `random`, `numpy` e `torch` (`set_seed`), além dos workers e gerador dos `DataLoader`s (`seed_worker`, `torch.Generator`).
- Tempos de treino e inferência são cronometrados com sincronização CUDA (`torch.cuda.synchronize()`) e variam conforme a GPU utilizada (registrada automaticamente em `config.json -> hardware`).
