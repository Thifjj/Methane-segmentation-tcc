"""Modelos do benchmark padronizado.

- HyperSTARCOPOficial / carregar_hyperstarcop: copia de Methane-segmentation-tcc/Modelos/HyperStarcop_oficial.py.
- Demais classes: copias exatas das classes usadas no TCC (repositorio Minha_implementacao/Modelos),
  com align_corners=True, como foram treinadas. NAO sao as variantes adaptadas para a DPU.
"""
from .HyperStarcop_oficial import HyperSTARCOPOficial, carregar_hyperstarcop
from .UNet_MobileNet_v3 import UNetMobileNetV3
from .UNet_MobileNetV3_AttentionGates import UNetMobileNetV3AttentionGates
from .UNet_SegFormer import SegFormerB0
from .UNet_SegFormer_AttentionGates import SegFormerB0_Attention
