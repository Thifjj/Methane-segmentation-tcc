"""Parametros e GMACs (thop) sobre entrada 1x4x512x512, mesmo criterio do artigo. Gera gmacs.csv."""
import sys

sys.dont_write_bytecode = True

import csv
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

import torch  # noqa: E402
from thop import profile  # noqa: E402

from benchmark_nao_embarcado.model_loader import NOVOS_MODELOS, load_model  # noqa: E402

linhas = []
for alias in NOVOS_MODELOS:
    model = load_model(alias, torch.device("cpu"))
    macs, _ = profile(model, inputs=(torch.randn(1, 4, 512, 512),), verbose=False)
    linhas.append(dict(modelo=alias, parametros=sum(p.numel() for p in model.parameters()), gmacs=macs / 1e9))
    print(linhas[-1], flush=True)
with open(RAIZ / "gmacs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=linhas[0].keys())
    w.writeheader()
    w.writerows(linhas)
