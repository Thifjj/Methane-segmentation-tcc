## Execucoes concluidas por modelo e alvo

|  | cpu | cuda |
|---|---|---|
| hyperstarcop | 3 | 3 |
| mnv3_bce | 3 | 3 |
| mnv3_fd | 3 | 3 |
| mnv3_ag_bce | 3 | 3 |
| mnv3_ag_fd | 3 | 3 |
| segformer_bce | 3 | 3 |
| segformer_fd | 3 | 3 |
| segformer_ag_bce | 3 | 3 |
| segformer_ag_fd | 3 | 3 |

## Tabela 1 - Parametros e custo (entrada 4x512x512)

|  | parametros | checkpoint_tamanho_mb | gmacs |
|---|---|---|---|
| HyperSTARCOP | 6629233 | 76.292 | 13.604 |
| MNv3-S BCE | 1651953 | 6.454 | 2.804 |
| MNv3-S F-D | 1651953 | 6.454 | 2.804 |
| MNv3-S+AG BCE | 1687189 | 6.627 | 2.919 |
| MNv3-S+AG F-D | 1687189 | 6.626 | 2.919 |
| SegFormer-B0 BCE | 1675137 | 6.419 | 5.596 |
| SegFormer-B0 F-D | 1675137 | 6.420 | 5.596 |
| SegFormer-B0+AG BCE | 1874442 | 7.207 | 7.030 |
| SegFormer-B0+AG F-D | 1874442 | 7.207 | 7.030 |

## Tabela 2 - Qualidade (validacao oficial, valores da CPU)

|  | F1 Global | F1 Fortes | F1 Fracas | AUPRC | IoU | FPR s/ pluma (1e-3) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 0.4558 | 0.8319 | 0.4272 | 0.7329 | 0.2952 | 5.1745 |
| MNv3-S BCE | 0.5695 | 0.7248 | 0.5579 | 0.6746 | 0.3981 | 1.7414 |
| MNv3-S F-D | 0.6063 | 0.8013 | 0.5997 | 0.6316 | 0.4350 | 1.9882 |
| MNv3-S+AG BCE | 0.6176 | 0.7173 | 0.5403 | 0.6711 | 0.4468 | 0.6618 |
| MNv3-S+AG F-D | 0.6243 | 0.7914 | 0.4912 | 0.5425 | 0.4538 | 1.1249 |
| SegFormer-B0 BCE | 0.6282 | 0.7274 | 0.5637 | 0.6422 | 0.4580 | 0.6965 |
| SegFormer-B0 F-D | 0.6435 | 0.7350 | 0.6044 | 0.6496 | 0.4744 | 0.6828 |
| SegFormer-B0+AG BCE | 0.6141 | 0.7069 | 0.5784 | 0.6603 | 0.4431 | 0.7120 |
| SegFormer-B0+AG F-D | 0.6950 | 0.7470 | 0.6262 | 0.6478 | 0.5326 | 0.2442 |

Maior variacao de qualquer metrica entre todas as execucoes (CPU, GPU e repeticoes) de um mesmo modelo: 1.56e-04

## Conferencia da qualidade: este benchmark / referencia

| Modelo | Ref. | f1_global | f1_strong_plume | f1_weak_plume | auprc | iou | fpr_sem_pluma (1e-3) |
|---|---|---|---|---|---|---|---|
| HyperSTARCOP | artigo | 0.4558 / 0.4558 | 0.8319 / 0.8319 | 0.4272 / 0.4272 | 0.7329 / 0.7329 | 0.2952 / 0.2952 | 5.1745 / 5.1740 |
| MNv3-S BCE | TCC | 0.5695 / 0.5695 | 0.7248 / 0.7248 | 0.5579 / 0.5579 | 0.6746 / 0.6746 | 0.3981 / 0.3981 | 1.7414 / 1.7420 |
| MNv3-S F-D | TCC | 0.6063 / 0.6062 | 0.8013 / 0.8013 | 0.5997 / 0.5997 | 0.6316 / 0.6316 | 0.4350 / 0.4349 | 1.9882 / 1.9900 |
| MNv3-S+AG BCE | TCC | 0.6176 / 0.6176 | 0.7173 / 0.7173 | 0.5403 / 0.5403 | 0.6711 / 0.6711 | 0.4468 / 0.4467 | 0.6618 / 0.6620 |
| MNv3-S+AG F-D | TCC | 0.6243 / 0.6243 | 0.7914 / 0.7914 | 0.4912 / 0.4912 | 0.5425 / 0.5424 | 0.4538 / 0.4538 | 1.1249 / 1.1250 |
| SegFormer-B0 BCE | TCC | 0.6282 / 0.6282 | 0.7274 / 0.7274 | 0.5637 / 0.5636 | 0.6422 / 0.6421 | 0.4580 / 0.4579 | 0.6965 / 0.6960 |
| SegFormer-B0 F-D | TCC | 0.6435 / 0.6435 | 0.7350 / 0.7349 | 0.6044 / 0.6044 | 0.6496 / 0.6496 | 0.4744 / 0.4744 | 0.6828 / 0.6830 |
| SegFormer-B0+AG BCE | TCC | 0.6141 / 0.6141 | 0.7069 / 0.7069 | 0.5784 / 0.5784 | 0.6603 / 0.6603 | 0.4431 / 0.4432 | 0.7120 / 0.7120 |
| SegFormer-B0+AG F-D | TCC | 0.6950 / 0.6950 | 0.7470 / 0.7470 | 0.6262 / 0.6262 | 0.6478 / 0.6478 | 0.5326 / 0.5326 | 0.2442 / 0.2440 |

## Tabela 3(a) Throughput (img/s) - media ± desvio amostral

|  | E2E CPU | E2E GPU | Model-only CPU | Model-only GPU |
|---|---|---|---|---|
| HyperSTARCOP | 3.02 ± 0.03 | 17.91 ± 1.27 | 3.34 ± 0.01 | 71.13 ± 3.41 |
| MNv3-S BCE | 7.45 ± 0.01 | 19.34 ± 0.63 | 10.39 ± 0.29 | 79.28 ± 4.91 |
| MNv3-S F-D | 7.54 ± 0.01 | 19.32 ± 0.75 | 10.12 ± 0.59 | 79.59 ± 3.98 |
| MNv3-S+AG BCE | 7.07 ± 0.02 | 18.26 ± 0.67 | 9.23 ± 0.04 | 64.02 ± 3.46 |
| MNv3-S+AG F-D | 6.98 ± 0.02 | 18.13 ± 0.99 | 9.13 ± 0.10 | 63.84 ± 3.97 |
| SegFormer-B0 BCE | 5.04 ± 0.02 | 23.63 ± 0.92 | 6.22 ± 0.06 | 263.78 ± 15.96 |
| SegFormer-B0 F-D | 5.07 ± 0.06 | 23.61 ± 0.85 | 6.14 ± 0.04 | 270.30 ± 12.86 |
| SegFormer-B0+AG BCE | 4.02 ± 0.04 | 22.02 ± 0.88 | 4.65 ± 0.02 | 158.40 ± 8.09 |
| SegFormer-B0+AG F-D | 4.02 ± 0.03 | 22.18 ± 0.73 | 4.66 ± 0.02 | 159.96 ± 6.90 |

## Tabela 3(b) Potencia media GPU - NVML (W) - media ± desvio amostral

|  | E2E GPU | Model-only GPU |
|---|---|---|
| HyperSTARCOP | 30.8 ± 1.1 | 65.2 ± 1.9 |
| MNv3-S BCE | 23.3 ± 0.7 | 44.0 ± 0.6 |
| MNv3-S F-D | 23.2 ± 0.7 | 44.2 ± 0.6 |
| MNv3-S+AG BCE | 23.9 ± 0.6 | 42.7 ± 0.4 |
| MNv3-S+AG F-D | 24.3 ± 1.1 | 42.7 ± 0.7 |
| SegFormer-B0 BCE | 22.7 ± 0.7 | 70.7 ± 2.9 |
| SegFormer-B0 F-D | 22.8 ± 0.6 | 68.3 ± 1.5 |
| SegFormer-B0+AG BCE | 24.2 ± 0.8 | 63.4 ± 0.7 |
| SegFormer-B0+AG F-D | 24.2 ± 1.0 | 63.2 ± 2.0 |

## Tabela 3(c) Energia por imagem GPU - NVML (J/img) - media ± desvio amostral

|  | E2E GPU | Model-only GPU |
|---|---|---|
| HyperSTARCOP | 1.730 ± 0.178 | 0.918 ± 0.024 |
| MNv3-S BCE | 1.206 ± 0.079 | 0.556 ± 0.030 |
| MNv3-S F-D | 1.203 ± 0.083 | 0.557 ± 0.025 |
| MNv3-S+AG BCE | 1.313 ± 0.081 | 0.669 ± 0.038 |
| MNv3-S+AG F-D | 1.345 ± 0.137 | 0.672 ± 0.054 |
| SegFormer-B0 BCE | 0.962 ± 0.070 | 0.268 ± 0.006 |
| SegFormer-B0 F-D | 0.965 ± 0.059 | 0.253 ± 0.007 |
| SegFormer-B0+AG BCE | 1.103 ± 0.081 | 0.401 ± 0.020 |
| SegFormer-B0+AG F-D | 1.093 ± 0.080 | 0.395 ± 0.005 |

## Tabela 4 - Tempo por etapa E2E, CPU (ms/img, media de 3)

|  | Leit. | Norm. | Modelo | Thr. | Total | Leit. (%) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 29.7 | 4.3 | 297.5 | 0.2 | 331.6 | 8.9 |
| MNv3-S BCE | 29.9 | 4.2 | 99.9 | 0.2 | 134.2 | 22.3 |
| MNv3-S F-D | 29.5 | 4.1 | 98.8 | 0.2 | 132.6 | 22.3 |
| MNv3-S+AG BCE | 29.4 | 4.1 | 107.7 | 0.2 | 141.4 | 20.8 |
| MNv3-S+AG F-D | 29.5 | 4.1 | 109.5 | 0.2 | 143.3 | 20.6 |
| SegFormer-B0 BCE | 30.0 | 4.1 | 164.2 | 0.2 | 198.5 | 15.1 |
| SegFormer-B0 F-D | 30.1 | 4.2 | 162.7 | 0.2 | 197.1 | 15.3 |
| SegFormer-B0+AG BCE | 29.6 | 4.1 | 214.7 | 0.2 | 248.7 | 11.9 |
| SegFormer-B0+AG F-D | 29.6 | 4.2 | 215.1 | 0.2 | 249.0 | 11.9 |

Maior desvio padrao entre repeticoes: 3.5 ms

## Tabela 4 - Tempo por etapa E2E, GPU (ms/img, media de 3)

|  | Leit. | Norm. | Modelo | Thr. | Total | Leit. (%) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 31.7 | 4.4 | 19.7 | 0.2 | 56.0 | 56.7 |
| MNv3-S BCE | 29.7 | 4.1 | 17.7 | 0.2 | 51.7 | 57.5 |
| MNv3-S F-D | 29.7 | 4.1 | 17.8 | 0.2 | 51.8 | 57.3 |
| MNv3-S+AG BCE | 29.7 | 4.1 | 20.8 | 0.2 | 54.8 | 54.2 |
| MNv3-S+AG F-D | 30.0 | 4.2 | 20.9 | 0.2 | 55.2 | 54.2 |
| SegFormer-B0 BCE | 29.8 | 4.1 | 8.2 | 0.2 | 42.3 | 70.4 |
| SegFormer-B0 F-D | 29.8 | 4.1 | 8.3 | 0.2 | 42.4 | 70.3 |
| SegFormer-B0+AG BCE | 30.0 | 4.1 | 11.2 | 0.2 | 45.4 | 66.0 |
| SegFormer-B0+AG F-D | 29.6 | 4.1 | 11.1 | 0.2 | 45.1 | 65.7 |

Maior desvio padrao entre repeticoes: 3.9 ms