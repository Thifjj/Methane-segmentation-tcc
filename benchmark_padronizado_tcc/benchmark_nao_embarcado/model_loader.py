"""Carregador dos 9 modelos do benchmark padronizado (substitui o model_loader.py original).

benchmark_dpu.py importa daqui `load_model` e `NOVOS_MODELOS`; o caminho do checkpoint que ele
registra/hasheia e PROJECT_ROOT / "Modelos_treinados" / NOVOS_MODELOS[alias][1].
"""
from pathlib import Path

import torch

import Modelos

RAIZ = Path(__file__).resolve().parents[1]

# alias: (classe, checkpoint relativo a Modelos_treinados/)
NOVOS_MODELOS = {
    "hyperstarcop": ("HyperSTARCOPOficial", "HyperSTARCOP_oficial/final_checkpoint_model.ckpt"),
    "mnv3_bce": ("UNetMobileNetV3", "MobileNet_v3_BCE_mag1c_rgb.pth"),
    "mnv3_fd": ("UNetMobileNetV3", "MobileNet_v3_FD_mag1c_rgb.pth"),
    "mnv3_ag_bce": ("UNetMobileNetV3AttentionGates", "MobileNetV3_AttentionGates_BCE_mag1c_rgb.pth"),
    "mnv3_ag_fd": ("UNetMobileNetV3AttentionGates", "MobileNetV3_AttentionGates_FD_mag1c_rgb.pth"),
    "segformer_bce": ("SegFormerB0", "UNet_SegFormer_mag1c_rgb.pth"),
    "segformer_fd": ("SegFormerB0", "UNet_SegFormer_FD_mag1c_rgb.pth"),
    "segformer_ag_bce": ("SegFormerB0_Attention", "UNet_SegFormer_AttGate_BCE_mag1c_rgb.pth"),
    "segformer_ag_fd": ("SegFormerB0_Attention", "UNet_SegFormer_AttGate_FD_mag1c_rgb.pth"),
}


def load_model(nome_modelo, device, align_corners=None):
    classe, checkpoint = NOVOS_MODELOS[nome_modelo]
    caminho = RAIZ / "Modelos_treinados" / checkpoint
    if nome_modelo == "hyperstarcop":
        return Modelos.carregar_hyperstarcop(caminho, device)
    model = getattr(Modelos, classe)(in_channels=4, out_channels=1)
    model.load_state_dict(torch.load(caminho, map_location=device, weights_only=True), strict=True)
    return model.to(device).eval()
