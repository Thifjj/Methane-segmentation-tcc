"""Gera uma figura de demonstração em grade 2x2: RGB, mag1c, referência e TP/FP/FN.

Modelo: U-Net MobileNetV3-Small com Attention Gates, treinada com Focal-Dice.
A máscara segue a validação oficial do projeto (logit > 0 + abertura 3x3 em cruz).

Uso, a partir da raiz do repositório:
    python -m benchmark_nao_embarcado.gerar_figura_demo [id_amostra]

Sem ID, usa o tile TILE_PADRAO, um exemplo favorável (F1 alto), não típico.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch

from Testes.Teste_Unet import binary_opening

from .dataset import carregar_label, carregar_sample
from .metricas import calcular_metricas
from .model_loader import NOVOS_MODELOS, load_model
from .preprocess import preprocess

MODELO = "attentiongates_dpu_focaldice_artigo"
NOME_FIGURA = "U-Net MobileNetV3-Small + Attention Gates (Focal-Dice)"
PREFIXO = "inferencia_mnv3_attention_gates_focaldice"
RAIZ_REPO = Path(__file__).resolve().parents[1]
TILE_PADRAO = "ang20191018t165503_r2660_c460_w151_h151"
TITULO_PREDICAO = "MNv3 U-Net AG (Focal-Dice)"
CORES = ("#ffffff", "#00ff00", "#0000ff", "#ff0000")  # TN, TP, FP, FN
CORES_REFERENCIA = ("#000000", "#ffffbf")  # fundo, pluma
ESTILO = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11,
    "pdf.fonttype": 42,
}


def inferir(model, pasta, device):
    # carregar_sample devolve mag1c, 640, 550, 460 nm.
    mag1c, r, g, b = carregar_sample(pasta)
    # Ordem usada no treino: mag1c, 460, 550, 640 nm.
    entrada = preprocess([mag1c, b, g, r]).to(device)
    kernel = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=device)
    with torch.inference_mode():
        pred = binary_opening(model(entrada) > 0, kernel).squeeze().cpu()
    label = carregar_label(pasta) > 0
    assert pred.shape == label.shape == mag1c.shape

    rgb = torch.stack([r, g, b], dim=-1).numpy()
    rgb = np.clip(rgb / np.percentile(rgb, 99), 0, 1)
    return rgb, mag1c.numpy(), label.numpy(), pred.numpy()


def desenhar(resultado, destino, formatos):
    rgb, mag1c, label, pred = resultado
    erros = np.zeros(label.shape, dtype=np.uint8)
    erros[pred & label] = 1
    erros[pred & ~label] = 2
    erros[~pred & label] = 3

    with plt.rc_context(ESTILO):
        # Terceira coluna estreita: colorbar do mag1c e legenda, à direita.
        fig, axes = plt.subplots(2, 3, figsize=(7.6, 6.8), layout="constrained",
                                 gridspec_kw={"width_ratios": (1, 1, 0.22)})
        paineis = (
            (axes[0, 0], rgb, "RGB bands", {}),
            (axes[0, 1], mag1c, "mag1c", {"cmap": "magma", "vmin": 0, "vmax": 1750}),
            (axes[1, 0], label, "Ground truth",
             {"cmap": ListedColormap(CORES_REFERENCIA), "vmin": 0, "vmax": 1}),
            (axes[1, 1], erros, TITULO_PREDICAO,
             {"cmap": ListedColormap(CORES), "vmin": 0, "vmax": 3}),
        )
        imagens = []
        for ax, imagem, titulo, kwargs in paineis:
            # "none": o PDF guarda os pixels originais, sem reamostragem.
            imagens.append(ax.imshow(imagem, interpolation="none", **kwargs))
            ax.set_title(titulo)
            ax.set_xticks([])
            ax.set_yticks([])
            for borda in ax.spines.values():
                borda.set_visible(ax is axes[1, 1])  # só delimita o fundo branco

        for ax in axes[:, 2]:
            ax.axis("off")
        barra = axes[0, 2].inset_axes((0.0, 0.0, 0.25, 1.0))
        fig.colorbar(imagens[1], cax=barra, extend="max", label="mag1c (ppm·m)")
        axes[1, 2].legend(
            handles=[Patch(facecolor=cor, edgecolor="black", linewidth=0.5, label=nome)
                     for cor, nome in zip(CORES[1:] + CORES[:1], ("TP", "FP", "FN", "TN"))],
            loc="center left", bbox_to_anchor=(-0.15, 0.5), frameon=False)

        for formato in formatos:
            arquivo = destino.with_name(f"{destino.name}.{formato}")
            fig.savefig(arquivo, dpi=300, bbox_inches="tight")
            print(arquivo)
        plt.close(fig)


def registrar(destino, nome):
    """Grava, ao lado da figura, um .txt com tile, modelo, checkpoint e data."""
    arquitetura, checkpoint = NOVOS_MODELOS[MODELO]
    caminho = RAIZ_REPO / "Modelos_treinados" / checkpoint
    if not caminho.is_file():  # mesma resolucao do model_loader
        caminho = caminho.parent / "Modelo_artigo" / caminho.name
    linhas = [f"tile: {nome}",
              f"modelo: {NOME_FIGURA}",
              f"alias: {MODELO}",
              f"classe: {arquitetura}",
              f"checkpoint: {caminho.relative_to(RAIZ_REPO)}",
              f"data: {datetime.now().astimezone().isoformat(timespec='seconds')}"]
    destino.with_name(f"{destino.name}.txt").write_text("\n".join(linhas) + "\n",
                                                        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("amostra", nargs="?", default=TILE_PADRAO,
                        help="ID da pasta do conjunto de teste")
    parser.add_argument("--data-root", type=Path, default=RAIZ_REPO / "STARCOP_test")
    parser.add_argument("--saida", type=Path,
                        default=RAIZ_REPO / "benchmark_nao_embarcado" / "figuras_demo")
    args = parser.parse_args()

    tabela = pd.read_csv(args.data_root / "test.csv")
    nome = args.amostra
    if nome not in set(tabela["id"]) or not (args.data_root / nome).is_dir():
        parser.error(f"amostra ausente do conjunto de teste: {nome}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    model = load_model(MODELO, device)
    args.saida.mkdir(parents=True, exist_ok=True)

    resultado = inferir(model, args.data_root / nome, device)
    _, _, label, pred = resultado
    tp, fp, fn, _, _, _, f1, iou = calcular_metricas(
        torch.from_numpy(pred), torch.from_numpy(label))
    qplume = tabela.loc[tabela["id"] == nome, "qplume"].iloc[0]
    print(f"{nome}: qplume={qplume:.1f} TP={tp} FP={fp} FN={fn} F1={f1:.4f} IoU={iou:.4f}")
    destino = args.saida / f"{PREFIXO}_{nome}"
    desenhar(resultado, destino, ("png", "pdf"))
    registrar(destino, nome)


if __name__ == "__main__":
    main()
