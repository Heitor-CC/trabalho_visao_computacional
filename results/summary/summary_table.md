| Experimento | Modelo | Res. | Parâm. (total) | Parâm. (trein.) | Acc. val (%) | Acc. teste (%) | Épocas | Treino (min) | s/época | Inferência (ms/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p1_exp1_kernel5 | CustomCNN-Kernel5 | 32 | 1.32M | 1.32M | 88.50 | — | 30 | 9.1 | 18.2 | 0.0683 |
| p1_exp2_dropout02 | CustomCNN-Dropout02 | 32 | 814.6k | 814.6k | 89.16 | — | 30 | 7.3 | 14.5 | 0.0390 |
| p2_baseline | CustomCNN-baseline | 32 | 814.6k | 814.6k | 88.08 | — | 30 | 11.7 | 23.4 | 0.0461 |
| p2_exp1_sem_bn | CustomCNN-SemBatchNorm | 32 | 814.1k | 814.1k | 82.40 | — | 30 | 11.2 | 22.4 | 0.0464 |
| p2_exp2_profundidade_2blocos | CustomCNN-2Blocos | 32 | 1.12M | 1.12M | 83.62 | — | 30 | 11.2 | 22.4 | 0.0409 |
| p2_exp2_profundidade_4blocos | CustomCNN-4Blocos | 32 | 1.44M | 1.44M | 89.82 | 89.44 | 30 | 11.2 | 22.4 | 0.0534 |
| p3_resnet18_frozen_128 | ResNet18-frozen | 128 | 11.18M | 5.1k | 85.50 | — | 30 | 8.6 | 17.2 | 0.6589 |
| p3_resnet18_full_128 | ResNet18-full | 128 | 11.18M | 11.18M | 96.38 | 96.08 | 30 | 22.5 | 45.0 | 0.4665 |
| p3_resnet18_full_difflr_128 | ResNet18-full-difflr | 128 | 11.18M | 11.18M | 96.38 | — | 30 | 22.7 | 45.4 | 0.6061 |
| p3_resnet18_partial_128 | ResNet18-partial | 128 | 11.18M | 8.40M | 94.44 | — | 30 | 10.9 | 21.7 | 0.4608 |
| p3_resnet18_scratch_128 | ResNet18-scratch | 128 | 11.18M | 11.18M | 91.88 | — | 30 | 22.5 | 45.0 | 0.4665 |
| p4_mobilenetv2_frozen_128 | MobileNetV2-frozen | 128 | 2.24M | 12.8k | 85.56 | — | 30 | 10.4 | 20.8 | 0.4001 |
| p4_mobilenetv2_full_128 | MobileNetV2-full | 128 | 2.24M | 2.24M | 96.18 | 95.48 | 30 | 18.3 | 36.6 | 0.3254 |
| p4_mobilenetv2_partial_128 | MobileNetV2-partial | 128 | 2.24M | 1.69M | 94.40 | — | 30 | 13.7 | 27.4 | 0.3213 |

*Acc. val = melhor acurácia de validação; Acc. teste só é preenchida para configurações finais. Inferência medida no conjunto de teste quando disponível, senão na validação.*
