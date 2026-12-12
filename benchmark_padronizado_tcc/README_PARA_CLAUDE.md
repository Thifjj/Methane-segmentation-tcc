# Benchmark padronizado — 9 modelos do TCC (instruções para o Claude)

Você (Claude) vai executar, na máquina do Thiago, o **mesmo benchmark não embarcado do artigo** (o `benchmark_dpu.py` do repositório `Methane-segmentation-tcc`) nos **9 modelos do TCC do João**. O objetivo é ter todos os modelos — incluindo o SegFormer-B0, que falta no artigo — medidos na mesma plataforma do artigo, com throughput, latência por etapa, energia de **CPU (RAPL)** e de **GPU (NVML)**, e qualidade.

Esta pasta é autocontida: não depende do repositório `Methane-segmentation-tcc` nem do `Minha_implementacao`. **O dataset não está incluído**; use o `STARCOP_test` que já existe na máquina.

## Regras

1. **Não altere o protocolo.** Não mexa em `benchmark_nao_embarcado/benchmark_dpu.py`, `energia.py`, `dataset.py`, `metricas.py` nem em `Utils/DataLoader.py`. São cópias byte a byte do repositório do artigo; os SHA-256 estão no fim deste arquivo.
2. **Use apenas os modelos desta pasta.** São as classes originais do TCC (`align_corners=True`, como foram treinadas). **Não** use as variantes adaptadas para a DPU do repositório do artigo (`UNetMobileNetV3_dpu`, `UNetMobileNetV3AttentionGatesDPU`, `*_DPU.py`) nem os checkpoints de `Modelos_treinados/Modelo_artigo/`. Os pesos e as arquiteturas são outros.
3. **Execute tudo, sem `--limit`:** 342 imagens, 3 repetições, CUDA e CPU. Durante a medição, a máquina não deve rodar outras cargas pesadas (navegador com vídeo, compilação, outro treino).
4. Se a qualidade não bater com a tabela "Qualidade esperada", **pare e investigue** antes de seguir. Divergência de qualidade significa modelo, pesos ou dados errados.

## Conteúdo da pasta

| Caminho | O que é |
|---|---|
| `rodar_benchmark.py` | Executor. Confere os checkpoints e as fontes de energia, faz uma pré-leitura dos `.tif` e chama `benchmark_dpu.executar()` para cada alvo × repetição × modelo. |
| `gmacs.py` | Parâmetros e GMACs (thop, entrada 1×4×512×512) → `gmacs.csv`. |
| `consolidar.py` | Junta `resultados/` nas tabelas do artigo → `TABELAS_RESULTADOS.md`, `consolidado_desempenho.csv`, `consolidado_qualidade.csv`. |
| `benchmark_nao_embarcado/` | `benchmark_dpu.py`, `energia.py`, `dataset.py`, `metricas.py`: **cópias sem alteração** do repositório do artigo. `model_loader.py` foi reescrito e só registra e carrega os 9 modelos abaixo. |
| `Utils/DataLoader.py` | Cópia sem alteração (leitura dos `.tif` e normalização mag1c/1750, RGB/60, clip [0, 2]). |
| `Testes/Teste_Unet.py`, `VitisAI/common.py` | Subconjuntos mínimos: só `binary_opening`, `file_sha256`, `DEFAULT_PRODUCTS` e `PROJECT_ROOT`, com o mesmo código dos originais. |
| `Modelos/` | `HyperStarcop_oficial.py` (do repositório do artigo) e as 4 classes do TCC. |
| `Modelos_treinados/` | Os 9 checkpoints. |
| `referencia_pc_joao/` | Resultados completos da mesma execução no PC do João, para comparação. |

## Modelos

| Alias | Classe | Checkpoint (`Modelos_treinados/`) | Parâmetros | GMACs |
|---|---|---|---|---|
| `hyperstarcop` | `HyperSTARCOPOficial` (smp Unet, mobilenet_v2) | `HyperSTARCOP_oficial/final_checkpoint_model.ckpt` | 6.629.233 | 13,604 |
| `mnv3_bce` | `UNetMobileNetV3` | `MobileNet_v3_BCE_mag1c_rgb.pth` | 1.651.953 | 2,804 |
| `mnv3_fd` | `UNetMobileNetV3` | `MobileNet_v3_FD_mag1c_rgb.pth` | 1.651.953 | 2,804 |
| `mnv3_ag_bce` | `UNetMobileNetV3AttentionGates` | `MobileNetV3_AttentionGates_BCE_mag1c_rgb.pth` | 1.687.189 | 2,919 |
| `mnv3_ag_fd` | `UNetMobileNetV3AttentionGates` | `MobileNetV3_AttentionGates_FD_mag1c_rgb.pth` | 1.687.189 | 2,919 |
| `segformer_bce` | `SegFormerB0` | `UNet_SegFormer_mag1c_rgb.pth` | 1.675.137 | 5,596 |
| `segformer_fd` | `SegFormerB0` | `UNet_SegFormer_FD_mag1c_rgb.pth` | 1.675.137 | 5,596 |
| `segformer_ag_bce` | `SegFormerB0_Attention` | `UNet_SegFormer_AttGate_BCE_mag1c_rgb.pth` | 1.874.442 | 7,030 |
| `segformer_ag_fd` | `SegFormerB0_Attention` | `UNet_SegFormer_AttGate_FD_mag1c_rgb.pth` | 1.874.442 | 7,030 |

O `benchmark_dpu.py` escolhe a ordem de canais sozinho: `mag1c,640,550,460` para `hyperstarcop` e `mag1c,460,550,640` para os demais.

O MNv3-S+AG do artigo (variante DPU) tem 1.690.777 parâmetros; o do TCC tem 1.687.189. São modelos diferentes. O mesmo vale para os checkpoints de MNv3-S do artigo.

## Protocolo (idêntico ao do artigo)

- Conjunto: as 342 imagens do TEST do STARCOP, inteiras (512×512, 1 patch por imagem).
- Inferência: FP32, batch 1, 10 aquecimentos, 4 threads PyTorch.
- `model_only`: só a inferência, reutilizando as 4 primeiras entradas já preparadas.
- `end_to_end`: leitura dos `.tif`, normalização, transferência, modelo e limiar `logit > 0`.
- Qualidade: validação oficial separada (abertura morfológica 3×3 em cruz). AUPRC é a média do AP nas imagens com pluma. FPR sem pluma. F1 por grupo, com `difficulty=easy` como plumas fortes.
- 3 repetições por modelo e alvo; os resultados são média ± desvio amostral.
- Ordem de execução: alvo → repetição → modelo (`cuda` primeiro, depois `cpu`).
- Antes de medir, o executor lê uma vez todos os `.tif` usados (~1 GB). Assim nenhuma execução paga leitura de disco frio, e a etapa "Leitura" mede o decode do rasterio a partir do cache do SO. Isso foi feito igual no PC do João.

## Passo a passo (Linux)

### 1. Ambiente

Pode usar o `.venv` do repositório do artigo, se já tiver estes pacotes, ou criar um novo:

```bash
cd <pasta descompactada>/benchmark_padronizado_tcc
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # escolha o CUDA compatível com o driver
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

A última linha precisa mostrar `True` e o nome da GPU. O artigo usou PyTorch 2.5.1; se o `.venv` do artigo funcionar, prefira ele, para manter a mesma versão das medições anteriores.

### 2. Dataset

Localize a pasta `STARCOP_test`: ela contém `test.csv` e uma subpasta por cena, com `mag1c.tif`, `TOA_AVIRIS_460nm.tif`, `TOA_AVIRIS_550nm.tif`, `TOA_AVIRIS_640nm.tif` e `labelbinary.tif`. Nos comandos do README do artigo ela estava em `/media/jacques/games/Datasets/test/STARCOP_test`; confirme. O SHA-256 esperado do `test.csv` é `a32bc67e3650f1503f8533cad732fed513ad218dd76f5ee8d86e16f64ee48d14`; o benchmark grava esse hash no `config.json` de cada execução.

### 3. Liberar o RAPL (energia da CPU)

O RAPL precisa de permissão de leitura. Repita a cada boot:

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj
```

Se o caminho for outro, o próprio benchmark imprime o caminho bloqueado. No início da execução, a linha `Fontes de energia disponiveis:` deve listar uma fonte `cpu_...` e, com CUDA, `gpu_nvml`. Se aparecer `AVISO: energia da CPU (RAPL) indisponivel`, corrija a permissão antes de seguir: sem ela as colunas `cpu_*` ficam NaN.

### 4. Teste rápido (~2 min)

```bash
DATA=/media/jacques/games/Datasets/test/STARCOP_test   # ajuste
python rodar_benchmark.py --data-root "$DATA" --limit 3 --repeticoes 1 --warmup 1 --sem-pre-leitura --output-dir /tmp/teste_rapido
```

Deve terminar com `FIM.`, mostrar `Checkpoints conferidos (SHA-256): 9/9 OK` e listar as fontes de energia. Com 3 imagens o F1 sai 0, e isso é normal: essas cenas não têm pluma. Apague `/tmp/teste_rapido` depois.

### 5. Execução completa

No PC do João (Ryzen 5 2600, RTX 5060 Ti, HDD) levou cerca de 2 h 20 min: ~37 min de GPU e ~1 h 45 min de CPU. Na máquina do artigo deve ser mais rápido. Rode sem `sudo`, impedindo a suspensão, e salve o log:

```bash
systemd-inhibit --what=sleep:idle --why=benchmark \
  python -u rodar_benchmark.py --data-root "$DATA" 2>&1 | tee log_execucao.txt
```

Não interrompa o processo. Se cair no meio, rode de novo só o que faltou com `--modelos ... --devices ... --repeticoes N`. Cada execução grava uma pasta própria em `resultados/`, e o `consolidar.py` usa tudo o que estiver lá. Ao final devem existir **54 pastas** em `resultados/` (9 modelos × 2 alvos × 3 repetições).

### 6. Consolidar

```bash
python gmacs.py
python consolidar.py
```

Isso gera `TABELAS_RESULTADOS.md` com:

- execuções por modelo e alvo (deve dar 3 em todas as células);
- Tabela 1: parâmetros, tamanho do checkpoint e GMACs;
- Tabela 2: qualidade;
- conferência da qualidade com o TCC e com o artigo;
- Tabela 3: (a) throughput, (b, c) potência e energia da GPU (NVML), (d, e) potência e energia do pacote CPU (RAPL), (f) energia CPU+GPU — tudo em E2E e model-only, média ± desvio;
- Tabela 4: tempo por etapa E2E, separado para CPU e GPU.

### 7. O que devolver ao João

Compacte e envie: `TABELAS_RESULTADOS.md`, `consolidado_desempenho.csv`, `consolidado_qualidade.csv`, `gmacs.csv`, `log_execucao.txt` e a pasta `resultados/` inteira (tem `config.json` com hardware, versões e hashes de cada execução).

## Qualidade esperada (determinística)

A qualidade não depende da máquina. Ela deve bater com esta tabela até ~2×10⁻⁴; a maior variação observada entre CPU, GPU e repetições foi 1,6×10⁻⁴. O HyperSTARCOP reproduz exatamente a Tabela 2 do artigo, e os demais reproduzem o TCC.

| Modelo | F1 global | F1 fortes | F1 fracas | AUPRC | IoU | FPR s/ pluma (×10⁻³) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 0,4558 | 0,8319 | 0,4272 | 0,7329 | 0,2952 | 5,17 |
| MNv3-S BCE | 0,5695 | 0,7248 | 0,5579 | 0,6746 | 0,3981 | 1,74 |
| MNv3-S F-D | 0,6063 | 0,8013 | 0,5997 | 0,6316 | 0,4350 | 1,99 |
| MNv3-S+AG BCE | 0,6176 | 0,7173 | 0,5403 | 0,6711 | 0,4468 | 0,66 |
| MNv3-S+AG F-D | 0,6243 | 0,7914 | 0,4912 | 0,5425 | 0,4538 | 1,12 |
| SegFormer-B0 BCE | 0,6282 | 0,7274 | 0,5637 | 0,6422 | 0,4580 | 0,70 |
| SegFormer-B0 F-D | 0,6435 | 0,7350 | 0,6044 | 0,6496 | 0,4744 | 0,68 |
| SegFormer-B0+AG BCE | 0,6141 | 0,7069 | 0,5784 | 0,6603 | 0,4431 | 0,71 |
| SegFormer-B0+AG F-D | 0,6950 | 0,7470 | 0,6262 | 0,6478 | 0,5326 | 0,24 |

Se algum valor divergir, verifique nesta ordem: se o `--data-root` aponta para o TEST (342 cenas, hash do `test.csv`), se os SHA-256 dos checkpoints conferem (o executor já checa) e se não foi usada nenhuma classe `*_DPU`.

## Referência: PC do João (Windows 11)

Ryzen 5 2600, RTX 5060 Ti 16 GB (driver 591.74), PyTorch 2.10.0+cu128, dataset em HDD SATA. Só a GPU teve energia medida, porque o RAPL não é acessível no Windows. As tabelas completas estão em `referencia_pc_joao/TABELAS_RESULTADOS.md`. Resumo do throughput (img/s, média de 3):

| Modelo | E2E CPU | E2E GPU | Model-only CPU | Model-only GPU | Energia GPU E2E (J/img) | Energia GPU model-only (J/img) |
|---|---|---|---|---|---|---|
| HyperSTARCOP | 3,02 | 17,91 | 3,34 | 71,13 | 1,730 | 0,918 |
| MNv3-S BCE | 7,45 | 19,34 | 10,39 | 79,28 | 1,206 | 0,556 |
| MNv3-S F-D | 7,54 | 19,32 | 10,12 | 79,59 | 1,203 | 0,557 |
| MNv3-S+AG BCE | 7,07 | 18,26 | 9,23 | 64,02 | 1,313 | 0,669 |
| MNv3-S+AG F-D | 6,98 | 18,13 | 9,13 | 63,84 | 1,345 | 0,672 |
| SegFormer-B0 BCE | 5,04 | 23,63 | 6,22 | 263,78 | 0,962 | 0,268 |
| SegFormer-B0 F-D | 5,07 | 23,61 | 6,14 | 270,30 | 0,965 | 0,253 |
| SegFormer-B0+AG BCE | 4,02 | 22,02 | 4,65 | 158,40 | 1,103 | 0,401 |
| SegFormer-B0+AG F-D | 4,02 | 22,18 | 4,66 | 159,96 | 1,093 | 0,395 |

O throughput, a latência e a energia mudam com o hardware; a qualidade, não.

## SHA-256 dos arquivos

Checkpoints (também verificados automaticamente pelo `rodar_benchmark.py`):

```
96e274be943f64e028faded3bac3d1ee325ee7a79d6de2ee7f5deeaea1ef188d  HyperSTARCOP_oficial/final_checkpoint_model.ckpt
67f9c38b880d8efad5aa793118977077c8da42c7bcd00be88ee0f96680ea5199  MobileNet_v3_BCE_mag1c_rgb.pth
f1e17117f32ad0f40ca69f160ff59098fd6063ed12c57416b2addbeccd89517f  MobileNet_v3_FD_mag1c_rgb.pth
cae24a62523723daf6c49a2538270105c164d8ca57d716225cc6dc7738eaae7f  MobileNetV3_AttentionGates_BCE_mag1c_rgb.pth
374ec27f2af4b1e46d8ea8a64cadf29349be063c9455c02b99f77dc6ffb4adee  MobileNetV3_AttentionGates_FD_mag1c_rgb.pth
9a3bdf28aab5d433ac697e28a18fbf444e64624ed537220955d035964042f345  UNet_SegFormer_mag1c_rgb.pth
76eb1c536aa19a2644c2f837060f626f3da1156180f1ed07344bf9ef9d3e718b  UNet_SegFormer_FD_mag1c_rgb.pth
43da91b989cba49c2b3989fef6b7e9cbaad6e2a9bd8316a92af631aabb5483de  UNet_SegFormer_AttGate_BCE_mag1c_rgb.pth
8cf8dd76c20b57c6ebfbc4710dfa4ea73f7a1f7f89d00856d7dea37d00d65f9c  UNet_SegFormer_AttGate_FD_mag1c_rgb.pth
```

Código do protocolo, idêntico ao do repositório `Methane-segmentation-tcc`. Confira com `sha256sum benchmark_nao_embarcado/benchmark_dpu.py` aqui e no repositório:

```
98733feafb755cf2015b719780b8d46d129f843b363ba6c5f7960d02edd1d399  benchmark_nao_embarcado/benchmark_dpu.py
9abd2ee74ece44c4a44611034dcf55cd1a3244142e4a80f8ea6fb0808a5f3974  benchmark_nao_embarcado/energia.py
c49888e5088e7e9dab9f787d43e1efc6747ee73c5bfe571bf98a4bec59b69888  benchmark_nao_embarcado/dataset.py
d8952f6e4564232fe9745d27ecad2c1fb03f62936765300505f75c88800d600a  benchmark_nao_embarcado/metricas.py
36618ae14aabb8fd5b63c555f50ceae1ec93ad5815b63647a4177eceeeceaa4a  Utils/DataLoader.py
```
