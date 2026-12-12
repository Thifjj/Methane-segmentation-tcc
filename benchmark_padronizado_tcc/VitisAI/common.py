"""Subconjunto de VitisAI/common.py (Methane-segmentation-tcc) usado por benchmark_dpu.py.

Somente as constantes e funcoes que o protocolo importa; os valores sao identicos aos originais.
MODEL_REGISTRY fica vazio aqui: os modelos do benchmark vem de model_loader.NOVOS_MODELOS,
que o proprio benchmark_dpu.py mescla (MODEL_REGISTRY = {**MODEL_REGISTRY, **NOVOS_MODELOS}).
"""
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


DEFAULT_PRODUCTS = (
    "mag1c",
    "TOA_AVIRIS_460nm",
    "TOA_AVIRIS_550nm",
    "TOA_AVIRIS_640nm",
)

MODEL_REGISTRY = {}
