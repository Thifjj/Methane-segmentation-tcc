# Methane Segmentation

Este repositório reúne treinamento, quantização Vitis AI e benchmarks de segmentação de metano no STARCOP. Os resultados atuais do artigo usam 342 imagens de `STARCOP_test/test.csv`, com resolução 512×512.

## Onde encontrar cada etapa

- [Benchmark PyTorch CPU e GPU](benchmark_nao_embarcado/README.md): execução FP32, métricas e energia RAPL/NVML.
- [Benchmark ARM](benchmark_arm/README.md): ONNX Runtime FP32 no Cortex-A53 da ZCU104.
- [Benchmark DPU](benchmark_zcu104/codigos_c/README.md): XModels INT8, VART e medições na ZCU104.
- [Vitis AI](VitisAI/README.md): calibração, quantização e compilação.
- [Guia da ZCU104](GUIA_PROJETO_ZCU104.md): caminhos e sequência de execução.
- [Comparativo histórico CPU](benchmark_nao_embarcado/comparativo_benchmarks_starcop.md): coletas de setembro, fora da seleção atual do artigo.

## Estrutura do repositório

- `Modelos/`: arquiteturas PyTorch (UNet baseline, MobileNetV2/V3, ResNet34, SegFormer, PSA, variantes com Attention Gates e variantes `_DPU` compatíveis com o DPU da ZCU104). Veja `Modelos/INCOMPATIBILIDADES_VITIS_AI.txt` para as operações que o DPU não suporta.
- `Modelos_treinados/`: checkpoints `.pth` (BCE e Focal Dice) e o modelo HGQ2 `.keras`.
- `Treinos/`: `Treinamento_Unet.py` (treino FP32) e `Treinamento_unet_quantizado.py` (QAT com HGQ2, compatível com hls4ml; log em `LOG_treino_hgq_SegFormerB0_DPU_FD.md`).
- `Utils/`: `DataLoader.py` e `ConversorHGQ.py`, que converte modelos PyTorch para Keras 3 + HGQ2 via `torch.fx`.
- `VitisAI/`: calibração, quantização INT8, avaliação e compilação de XModels. `run_segformer_dpu.sh` processa em lote os quatro SegFormer DPU (BCE e Focal Dice, com e sem Attention Gates).
- `Testes/`, `STARCOP_test/`, `Datasets/`: teste dos modelos e dados do STARCOP.
- `README_COMMITS.md`: histórico de modificações até 05/10/2026.

## Atualizações recentes

- Novos modelos `UNet_SegFormer_DPU`, `UNet_SegFormer_AttentionGates` e `UNet_SegFormer_AttentionGates_DPU`, e `UNet_ResNet34_dpu`, com checkpoints BCE e Focal Dice.
- Treino quantizado (QAT) com HGQ2 do SegFormer B0 DPU com Focal Dice.
- Pipeline de quantização e compilação dos quatro SegFormer DPU para a ZCU104.
- XModels compilados adicionais em `VitisAI/build/vitis_ai/compiled/` (baseline, depth_reduced, skip_connections, resnet34_dpu).
- `calibration_ranges.py` removido do `VitisAI/`.

## Seleção atual do artigo

As cinco variantes com resultados GPU CUDA atuais são `attentiongates_dpu_bce_artigo`, `attentiongates_dpu_focaldice_artigo`, `mobilenet_v3_dpu_bce_artigo`, `mobilenet_v3_dpu_focaldice_artigo` e `hyperstarcop`. Cada pasta concluída em `benchmark_nao_embarcado/resultados_artigo/` contém 342 medições `model_only`, 342 `end_to_end` e validação separada. A soma de energia CPU+GPU inclui apenas o pacote CPU medido por RAPL e a GPU medida por NVML; não equivale ao consumo do computador na tomada.

Os resultados ARM e DPU usam protocolos e dispositivos diferentes. Confira checkpoint, ordem de canais, precisão e definição de FPS antes de comparar números entre plataformas.
