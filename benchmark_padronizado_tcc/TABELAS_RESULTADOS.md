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

Maior variacao de qualquer metrica entre todas as execucoes (CPU, GPU e repeticoes) de um mesmo modelo: 1.92e-04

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
| HyperSTARCOP | 5.95 ± 0.22 | 47.10 ± 0.34 | 6.70 ± 0.24 | 202.52 ± 1.33 |
| MNv3-S BCE | 16.83 ± 0.56 | 50.39 ± 0.40 | 23.35 ± 0.53 | 266.61 ± 0.90 |
| MNv3-S F-D | 16.70 ± 0.29 | 50.24 ± 0.46 | 23.32 ± 0.47 | 265.55 ± 4.67 |
| MNv3-S+AG BCE | 15.81 ± 0.48 | 47.85 ± 0.58 | 20.81 ± 0.69 | 213.66 ± 1.94 |
| MNv3-S+AG F-D | 15.22 ± 0.54 | 47.84 ± 0.41 | 20.59 ± 0.86 | 214.01 ± 2.48 |
| SegFormer-B0 BCE | 9.52 ± 0.18 | 57.33 ± 0.33 | 11.20 ± 0.41 | 626.35 ± 2.12 |
| SegFormer-B0 F-D | 9.52 ± 0.14 | 56.99 ± 0.23 | 11.27 ± 0.33 | 628.08 ± 2.36 |
| SegFormer-B0+AG BCE | 7.63 ± 0.16 | 54.18 ± 0.31 | 8.69 ± 0.27 | 401.26 ± 0.45 |
| SegFormer-B0+AG F-D | 7.58 ± 0.31 | 53.73 ± 0.66 | 8.81 ± 0.25 | 402.83 ± 0.93 |

## Tabela 3(b) Potencia media GPU - NVML (W) - media ± desvio amostral

|  | E2E GPU | Model-only GPU |
|---|---|---|
| HyperSTARCOP | 57.7 ± 1.3 | 134.7 ± 1.7 |
| MNv3-S BCE | 46.6 ± 0.9 | 80.6 ± 3.9 |
| MNv3-S F-D | 46.6 ± 1.2 | 80.9 ± 3.4 |
| MNv3-S+AG BCE | 46.5 ± 1.8 | 79.6 ± 6.3 |
| MNv3-S+AG F-D | 45.7 ± 2.8 | 72.8 ± 8.2 |
| SegFormer-B0 BCE | 48.5 ± 0.8 | 133.9 ± 6.8 |
| SegFormer-B0 F-D | 48.5 ± 1.8 | 137.3 ± 17.2 |
| SegFormer-B0+AG BCE | 50.2 ± 1.1 | 121.1 ± 10.5 |
| SegFormer-B0+AG F-D | 50.3 ± 0.7 | 128.7 ± 6.3 |

## Tabela 3(c) Energia por imagem GPU - NVML (J/img) - media ± desvio amostral

|  | E2E GPU | Model-only GPU |
|---|---|---|
| HyperSTARCOP | 1.226 ± 0.032 | 0.666 ± 0.008 |
| MNv3-S BCE | 0.925 ± 0.025 | 0.303 ± 0.014 |
| MNv3-S F-D | 0.929 ± 0.022 | 0.305 ± 0.008 |
| MNv3-S+AG BCE | 0.971 ± 0.038 | 0.373 ± 0.033 |
| MNv3-S+AG F-D | 0.956 ± 0.049 | 0.340 ± 0.035 |
| SegFormer-B0 BCE | 0.846 ± 0.012 | 0.215 ± 0.012 |
| SegFormer-B0 F-D | 0.851 ± 0.029 | 0.219 ± 0.027 |
| SegFormer-B0+AG BCE | 0.926 ± 0.025 | 0.302 ± 0.026 |
| SegFormer-B0+AG F-D | 0.937 ± 0.023 | 0.320 ± 0.016 |

## Tabela 3(d) Potencia media pacote CPU - RAPL (W) - media ± desvio amostral

|  | E2E CPU | E2E GPU | Model-only CPU | Model-only GPU |
|---|---|---|---|---|
| HyperSTARCOP | 79.0 ± 2.2 | 64.3 ± 0.3 | 81.4 ± 1.9 | 59.8 ± 3.3 |
| MNv3-S BCE | 76.6 ± 3.0 | 64.5 ± 0.1 | 81.6 ± 2.4 | 58.8 ± 0.3 |
| MNv3-S F-D | 76.4 ± 2.7 | 64.7 ± 0.1 | 81.6 ± 2.3 | 59.3 ± 0.5 |
| MNv3-S+AG BCE | 76.8 ± 2.5 | 65.1 ± 0.4 | 80.5 ± 2.3 | 60.4 ± 0.7 |
| MNv3-S+AG F-D | 76.5 ± 3.2 | 64.6 ± 0.2 | 82.6 ± 2.8 | 58.3 ± 0.5 |
| SegFormer-B0 BCE | 77.8 ± 2.6 | 64.9 ± 0.5 | 81.0 ± 3.0 | 60.2 ± 0.2 |
| SegFormer-B0 F-D | 77.7 ± 2.6 | 65.0 ± 0.2 | 80.3 ± 2.3 | 60.3 ± 0.8 |
| SegFormer-B0+AG BCE | 79.2 ± 2.4 | 64.8 ± 0.3 | 81.9 ± 2.7 | 59.0 ± 0.2 |
| SegFormer-B0+AG F-D | 80.5 ± 2.8 | 65.5 ± 0.7 | 80.9 ± 2.7 | 58.7 ± 1.3 |

## Tabela 3(e) Energia por imagem pacote CPU - RAPL (J/img) - media ± desvio amostral

|  | E2E CPU | E2E GPU | Model-only CPU | Model-only GPU |
|---|---|---|---|---|
| HyperSTARCOP | 13.307 ± 0.862 | 1.365 ± 0.008 | 12.165 ± 0.720 | 0.296 ± 0.018 |
| MNv3-S BCE | 4.561 ± 0.333 | 1.281 ± 0.011 | 3.498 ± 0.185 | 0.221 ± 0.002 |
| MNv3-S F-D | 4.580 ± 0.243 | 1.289 ± 0.012 | 3.501 ± 0.168 | 0.224 ± 0.006 |
| MNv3-S+AG BCE | 4.862 ± 0.307 | 1.361 ± 0.023 | 3.873 ± 0.236 | 0.283 ± 0.003 |
| MNv3-S+AG F-D | 5.028 ± 0.244 | 1.352 ± 0.014 | 4.020 ± 0.298 | 0.273 ± 0.004 |
| SegFormer-B0 BCE | 8.175 ± 0.392 | 1.132 ± 0.013 | 7.245 ± 0.519 | 0.097 ± 0.000 |
| SegFormer-B0 F-D | 8.168 ± 0.381 | 1.141 ± 0.007 | 7.138 ± 0.420 | 0.096 ± 0.001 |
| SegFormer-B0+AG BCE | 10.385 ± 0.164 | 1.197 ± 0.008 | 9.427 ± 0.224 | 0.147 ± 0.001 |
| SegFormer-B0+AG F-D | 10.638 ± 0.706 | 1.219 ± 0.021 | 9.184 ± 0.192 | 0.146 ± 0.003 |

## Tabela 3(f) Energia por imagem CPU+GPU (J/img) - media ± desvio amostral

|  | E2E GPU | Model-only GPU |
|---|---|---|
| HyperSTARCOP | 2.591 ± 0.040 | 0.961 ± 0.024 |
| MNv3-S BCE | 2.206 ± 0.036 | 0.523 ± 0.013 |
| MNv3-S F-D | 2.217 ± 0.021 | 0.528 ± 0.002 |
| MNv3-S+AG BCE | 2.332 ± 0.042 | 0.657 ± 0.034 |
| MNv3-S+AG F-D | 2.308 ± 0.036 | 0.613 ± 0.033 |
| SegFormer-B0 BCE | 1.979 ± 0.010 | 0.311 ± 0.012 |
| SegFormer-B0 F-D | 1.992 ± 0.022 | 0.315 ± 0.026 |
| SegFormer-B0+AG BCE | 2.123 ± 0.030 | 0.450 ± 0.027 |
| SegFormer-B0+AG F-D | 2.157 ± 0.043 | 0.466 ± 0.018 |

## Tabela 4 - Tempo por etapa E2E, CPU (ms/img, media de 3)

|  | Leit. | Norm. | Modelo | Thr. | Total | Leit. (%) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 14.9 | 1.2 | 152.1 | 0.1 | 168.3 | 8.9 |
| MNv3-S BCE | 15.3 | 1.4 | 42.7 | 0.1 | 59.5 | 25.8 |
| MNv3-S F-D | 15.4 | 1.3 | 43.1 | 0.1 | 59.9 | 25.7 |
| MNv3-S+AG BCE | 15.4 | 1.3 | 46.5 | 0.1 | 63.3 | 24.3 |
| MNv3-S+AG F-D | 15.4 | 2.0 | 48.2 | 0.1 | 65.7 | 23.4 |
| SegFormer-B0 BCE | 15.5 | 1.3 | 88.2 | 0.1 | 105.0 | 14.8 |
| SegFormer-B0 F-D | 15.5 | 1.3 | 88.2 | 0.1 | 105.1 | 14.7 |
| SegFormer-B0+AG BCE | 17.1 | 1.3 | 112.7 | 0.1 | 131.2 | 13.0 |
| SegFormer-B0+AG F-D | 16.0 | 1.3 | 114.7 | 0.1 | 132.0 | 12.1 |

Maior desvio padrao entre repeticoes: 6.3 ms

## Tabela 4 - Tempo por etapa E2E, GPU (ms/img, media de 3)

|  | Leit. | Norm. | Modelo | Thr. | Total | Leit. (%) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 14.2 | 1.1 | 5.9 | 0.1 | 21.2 | 66.9 |
| MNv3-S BCE | 14.1 | 1.1 | 4.6 | 0.1 | 19.8 | 71.1 |
| MNv3-S F-D | 14.2 | 1.1 | 4.6 | 0.1 | 19.9 | 71.2 |
| MNv3-S+AG BCE | 14.2 | 1.1 | 5.6 | 0.1 | 20.9 | 67.8 |
| MNv3-S+AG F-D | 14.2 | 1.1 | 5.6 | 0.1 | 20.9 | 67.9 |
| SegFormer-B0 BCE | 14.1 | 1.1 | 2.2 | 0.1 | 17.4 | 81.0 |
| SegFormer-B0 F-D | 14.2 | 1.1 | 2.2 | 0.1 | 17.5 | 80.9 |
| SegFormer-B0+AG BCE | 14.1 | 1.1 | 3.2 | 0.1 | 18.4 | 76.7 |
| SegFormer-B0+AG F-D | 14.2 | 1.1 | 3.2 | 0.1 | 18.6 | 76.5 |

Maior desvio padrao entre repeticoes: 0.3 ms