"""Benchmark nao embarcado padronizado (protocolo do artigo) para os 9 modelos do TCC.

Executa benchmark_nao_embarcado/benchmark_dpu.executar() -- o mesmo codigo do repositorio
Methane-segmentation-tcc, copiado sem alteracao -- para cada modelo, alvo (cuda/cpu) e repeticao.

Protocolo: 342 imagens do TEST, 512x512 inteiras, FP32, batch 1, 10 aquecimentos, fase
model_only (4 primeiras entradas preparadas reutilizadas) e fase end_to_end (leitura .tif,
normalizacao, transferencia, modelo, limiar logit>0), validacao oficial separada (abertura
morfologica 3x3 em cruz), 4 threads PyTorch, 3 repeticoes por modelo e alvo.

Energia: CPU pelo RAPL (Linux, /sys/class/powercap ou perf) e GPU pelo NVML -- o mesmo
MedidorEnergia do artigo. No Windows o NVML e lido de nvml.dll e a CPU fica NaN.

Uso:
    python rodar_benchmark.py --data-root /caminho/STARCOP_test
    python rodar_benchmark.py --data-root ... --limit 5 --repeticoes 1 --warmup 2   # teste rapido
"""
import sys

sys.dont_write_bytecode = True

import argparse
import ctypes
import os
import platform
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

# --- Compatibilidade Windows (o protocolo assume Linux); no Linux nada disso e ativado ---
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda _pid: set(range(os.cpu_count() or 1))

import torch  # noqa: E402

from benchmark_nao_embarcado import benchmark_dpu  # noqa: E402
from benchmark_nao_embarcado.energia import MedidorEnergia, medir_energia  # noqa: E402
from benchmark_nao_embarcado.model_loader import NOVOS_MODELOS  # noqa: E402
from VitisAI.common import file_sha256  # noqa: E402

SHA256 = {
    "HyperSTARCOP_oficial/final_checkpoint_model.ckpt": "96e274be943f64e028faded3bac3d1ee325ee7a79d6de2ee7f5deeaea1ef188d",
    "MobileNet_v3_BCE_mag1c_rgb.pth": "67f9c38b880d8efad5aa793118977077c8da42c7bcd00be88ee0f96680ea5199",
    "MobileNet_v3_FD_mag1c_rgb.pth": "f1e17117f32ad0f40ca69f160ff59098fd6063ed12c57416b2addbeccd89517f",
    "MobileNetV3_AttentionGates_BCE_mag1c_rgb.pth": "cae24a62523723daf6c49a2538270105c164d8ca57d716225cc6dc7738eaae7f",
    "MobileNetV3_AttentionGates_FD_mag1c_rgb.pth": "374ec27f2af4b1e46d8ea8a64cadf29349be063c9455c02b99f77dc6ffb4adee",
    "UNet_SegFormer_mag1c_rgb.pth": "9a3bdf28aab5d433ac697e28a18fbf444e64624ed537220955d035964042f345",
    "UNet_SegFormer_FD_mag1c_rgb.pth": "76eb1c536aa19a2644c2f837060f626f3da1156180f1ed07344bf9ef9d3e718b",
    "UNet_SegFormer_AttGate_BCE_mag1c_rgb.pth": "43da91b989cba49c2b3989fef6b7e9cbaad6e2a9bd8316a92af631aabb5483de",
    "UNet_SegFormer_AttGate_FD_mag1c_rgb.pth": "8cf8dd76c20b57c6ebfbc4710dfa4ea73f7a1f7f89d00856d7dea37d00d65f9c",
}

if os.name == "nt":
    def _nome_cpu():
        try:
            import winreg
            chave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(chave, "ProcessorNameString")[0].strip()
        except Exception:
            return platform.processor()

    _CPU = _nome_cpu()

    class _PathCompat(type(Path())):
        """Responde /proc/cpuinfo no Windows (usado so para registrar o nome da CPU)."""
        def read_text(self, *a, **k):
            if str(self).replace("\\", "/") == "/proc/cpuinfo":
                return f"model name\t: {_CPU}\n"
            return super().read_text(*a, **k)

    benchmark_dpu.Path = _PathCompat


class Medidor(MedidorEnergia):
    """MedidorEnergia do artigo; no Windows o NVML vem de nvml.dll (RAPL nao e acessivel)."""
    def _abrir_nvml(self):
        if os.name != "nt":
            return super()._abrir_nvml()
        try:
            nvml = ctypes.CDLL("nvml.dll")
            nvml.nvmlInit_v2.restype = ctypes.c_int
            if nvml.nvmlInit_v2() != 0:
                return
            self.nvml = nvml
            nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            nvml.nvmlDeviceGetTotalEnergyConsumption.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
            gpu = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(gpu)) != 0:
                return

            def ler_gpu():
                energia = ctypes.c_ulonglong()
                if nvml.nvmlDeviceGetTotalEnergyConsumption(gpu, ctypes.byref(energia)) != 0:
                    raise OSError("Contador de energia NVML indisponivel")
                return energia.value

            ler_gpu()
            self.fontes["gpu_nvml"] = (ler_gpu, 1e-3, None)
        except (OSError, AttributeError):
            pass


def verificar_checkpoints():
    erros = []
    for rel, esperado in SHA256.items():
        caminho = RAIZ / "Modelos_treinados" / rel
        if not caminho.is_file():
            erros.append(f"ausente: {caminho}")
        elif file_sha256(caminho) != esperado:
            erros.append(f"SHA-256 diferente: {caminho}")
    if erros:
        raise SystemExit("Checkpoints invalidos:\n  " + "\n  ".join(erros))
    print(f"Checkpoints conferidos (SHA-256): {len(SHA256)}/9 OK", flush=True)


def verificar_energia(devices):
    medidor = Medidor(torch.device("cuda" if "cuda" in devices and torch.cuda.is_available() else "cpu"))
    fontes = sorted(medidor.fontes)
    print(f"Fontes de energia disponiveis: {fontes or 'nenhuma'}", flush=True)
    if not any(f.startswith("cpu_") for f in fontes):
        print("AVISO: energia da CPU (RAPL) indisponivel -> colunas cpu_* ficarao NaN.", flush=True)
    if "cuda" in devices and "gpu_nvml" not in fontes:
        print("AVISO: energia da GPU (NVML) indisponivel -> colunas gpu_* ficarao NaN.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True,
                   help="Pasta STARCOP_test (contem test.csv e uma subpasta por cena com mag1c.tif, TOA_AVIRIS_*.tif, labelbinary.tif)")
    p.add_argument("--modelos", nargs="+", default=list(NOVOS_MODELOS), choices=list(NOVOS_MODELOS))
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"], choices=["cuda", "cpu"])
    p.add_argument("--repeticoes", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="0 = todas as 342 imagens")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--output-dir", default=str(RAIZ / "resultados"))
    p.add_argument("--sem-pre-leitura", action="store_true",
                   help="Nao ler os .tif uma vez antes de comecar (a pre-leitura evita que so a 1a execucao pague disco frio)")
    a = p.parse_args()

    data_root = Path(a.data_root).resolve()
    if not (data_root / "test.csv").is_file():
        raise SystemExit(f"test.csv nao encontrado em {data_root}")
    if "cuda" in a.devices and not torch.cuda.is_available():
        raise SystemExit("CUDA indisponivel neste PyTorch; use --devices cpu ou instale a build com CUDA.")
    verificar_checkpoints()
    verificar_energia(a.devices)

    if not a.sem_pre_leitura:
        import pandas as pd
        pastas = pd.read_csv(data_root / "test.csv")["folder"].map(lambda x: Path(x).name)
        total = 0
        for pasta in pastas:
            for prod in ("mag1c", "TOA_AVIRIS_460nm", "TOA_AVIRIS_550nm", "TOA_AVIRIS_640nm", "labelbinary"):
                total += len((data_root / pasta / f"{prod}.tif").read_bytes())
        print(f"Pre-leitura do cache: {len(pastas)} cenas, {total / 2**20:.1f} MB", flush=True)

    # Ordem: alvo -> repeticao -> modelo (mesma da execucao de referencia).
    for device in a.devices:
        for rep in range(1, a.repeticoes + 1):
            for alias in a.modelos:
                print(f"\n########## {device} | repeticao {rep}/{a.repeticoes} | {alias} ##########", flush=True)
                args = argparse.Namespace(
                    attention_dpu=alias, device=device, dataset="test", data_root=str(data_root),
                    csv=None, limit=a.limit, warmup=a.warmup, align_corners="false",
                    num_threads=a.num_threads, patch_size=512, patch_batch_size=1, image_batch_size=1,
                    output_dir=a.output_dir)
                benchmark_dpu.executar(args, Medidor, medir_energia)
                if device == "cuda":
                    torch.cuda.empty_cache()
    print("\nFIM. Agora rode: python gmacs.py && python consolidar.py", flush=True)


if __name__ == "__main__":
    main()
