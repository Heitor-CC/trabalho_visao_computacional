| Experimento | Modelo | Res. | Parâm. (total) | Parâm. (trein.) | Acc. val (%) | Acc. teste (%) | Épocas | Treino (min) | s/época | Inferência (ms/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p2_baseline | CustomCNN-baseline | 32 | 814.6k | 814.6k | 88.08 | — | 30 | 11.7 | 23.4 | 0.0461 |
| p2_exp1_sem_bn | CustomCNN-SemBatchNorm | 32 | 814.1k | 814.1k | 82.40 | — | 30 | 11.2 | 22.4 | 0.0464 |
| p2_exp2_profundidade_2blocos | CustomCNN-2Blocos | 32 | 1.12M | 1.12M | 83.62 | — | 30 | 11.2 | 22.4 | 0.0409 |
| p2_exp2_profundidade_4blocos | CustomCNN-4Blocos | 32 | 1.44M | 1.44M | 89.82 | 89.44 | 30 | 11.2 | 22.4 | 0.0534 |

*Acc. val = melhor acurácia de validação; Acc. teste só é preenchida para configurações finais. Inferência medida no conjunto de teste quando disponível, senão na validação.*
