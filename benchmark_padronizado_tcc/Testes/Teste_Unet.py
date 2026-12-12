"""Subconjunto de Testes/Teste_Unet.py (Methane-segmentation-tcc): apenas binary_opening, sem alteracao."""
import torch
from kornia.morphology import erosion, dilation


def binary_opening(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    eroded = torch.clamp(erosion(x.float(), kernel), 0, 1) > 0
    return torch.clamp(dilation(eroded.float(), kernel), 0, 1) > 0
