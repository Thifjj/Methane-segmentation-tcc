"""Consolida resultados/ nas tabelas do artigo (media e desvio amostral das repeticoes).

Gera TABELAS_RESULTADOS.md, consolidado_desempenho.csv e consolidado_qualidade.csv.
Na conferencia de qualidade, a referencia do HyperSTARCOP e o artigo; a dos demais, o TCC.
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
RES = AQUI / "resultados"
ORDEM = ["hyperstarcop", "mnv3_bce", "mnv3_fd", "mnv3_ag_bce", "mnv3_ag_fd",
         "segformer_bce", "segformer_fd", "segformer_ag_bce", "segformer_ag_fd"]
NOMES = {"hyperstarcop": "HyperSTARCOP", "mnv3_bce": "MNv3-S BCE", "mnv3_fd": "MNv3-S F-D",
         "mnv3_ag_bce": "MNv3-S+AG BCE", "mnv3_ag_fd": "MNv3-S+AG F-D",
         "segformer_bce": "SegFormer-B0 BCE", "segformer_fd": "SegFormer-B0 F-D",
         "segformer_ag_bce": "SegFormer-B0+AG BCE", "segformer_ag_fd": "SegFormer-B0+AG F-D"}
# Qualidade reportada no TCC (Tabela 3), para conferencia
# ordem das tuplas: F1 global, F1 fortes, F1 fracas, IoU, AUPRC, FPR sem pluma
TCC = {"mnv3_bce": (0.5695, 0.7248, 0.5579, 0.3981, 0.6746, 0.001742),
       "mnv3_fd": (0.6062, 0.8013, 0.5997, 0.4349, 0.6316, 0.001990),
       "mnv3_ag_bce": (0.6176, 0.7173, 0.5403, 0.4467, 0.6711, 0.000662),
       "mnv3_ag_fd": (0.6243, 0.7914, 0.4912, 0.4538, 0.5424, 0.001125),
       "segformer_bce": (0.6282, 0.7274, 0.5636, 0.4579, 0.6421, 0.000696),
       "segformer_fd": (0.6435, 0.7349, 0.6044, 0.4744, 0.6496, 0.000683),
       "segformer_ag_bce": (0.6141, 0.7069, 0.5784, 0.4432, 0.6603, 0.000712),
       "segformer_ag_fd": (0.6950, 0.7470, 0.6262, 0.5326, 0.6478, 0.000244)}
# Artigo, Tabela 2 (HyperSTARCOP medido pelo parceiro)
ARTIGO_HYPER = (0.4558, 0.8319, 0.4272, 0.2952, 0.7329, 0.005174)


def carregar():
    perf, qual = [], []
    for d in sorted(RES.iterdir()):
        if not (d / "benchmark_geral.csv").is_file() or not (d / "validacao_oficial/metricas_globais.csv").is_file():
            continue
        g = pd.read_csv(d / "benchmark_geral.csv")
        perf.append(g)
        q = pd.read_csv(d / "validacao_oficial/metricas_globais.csv")
        q["device"] = g["device"].iloc[0]
        q["run_dir"] = d.name
        qual.append(q)
    return pd.concat(perf, ignore_index=True), pd.concat(qual, ignore_index=True)


def md(df, floatfmt=None, index=True):
    """DataFrame -> tabela markdown (sem depender do pacote tabulate)."""
    def f(v):
        if isinstance(v, float) and floatfmt:  # inteiros ficam inteiros
            return format(v, floatfmt)
        return str(v)
    cab = ([""] if index else []) + [str(c) for c in df.columns]
    linhas = ["| " + " | ".join(cab) + " |", "|" + "|".join(["---"] * len(cab)) + "|"]
    for row in df.itertuples(index=True, name=None):
        i, vals = row[0], row[1:]
        cel = ([str(i)] if index else []) + [f(v) for v in vals]
        linhas.append("| " + " | ".join(cel) + " |")
    return "\n".join(linhas)


def ms(serie, casas):
    return f"{serie.mean():.{casas}f} ± {serie.std(ddof=1):.{casas}f}" if len(serie) > 1 else f"{serie.mean():.{casas}f}"


def main():
    global ORDEM
    perf, qual = carregar()
    ORDEM = [m for m in ORDEM if (perf.modelo == m).any()]  # execucoes parciais: so os modelos presentes
    perf["modelo_estagio"] = perf["sync_entrada_media_ms"] + perf["inferencia_media_ms"] + perf["sync_saida_media_ms"]
    linhas = []
    out = []

    # Repeticoes por modelo/alvo
    cont = perf[perf.modo == "model_only"].groupby(["modelo", "device"]).size().unstack(fill_value=0)
    out.append("## Execucoes concluidas por modelo e alvo\n\n" + md(cont.reindex(ORDEM)))

    # Tabela 1: parametros e GMACs
    t1 = perf.drop_duplicates("modelo").set_index("modelo").reindex(ORDEM)[["parametros", "checkpoint_tamanho_mb"]]
    gm = AQUI / "gmacs.csv"
    if gm.is_file():
        t1 = t1.join(pd.read_csv(gm).set_index("modelo")[["gmacs"]])
    t1["parametros"] = t1["parametros"].astype(int)
    t1.index = [NOMES[m] for m in t1.index]
    out.append("## Tabela 1 - Parametros e custo (entrada 4x512x512)\n\n" + md(t1, floatfmt=".3f"))

    # Tabela 2: qualidade (validacao oficial)
    cols = ["f1_global", "f1_strong_plume", "f1_weak_plume", "auprc", "iou", "fpr_sem_pluma"]
    var = qual.groupby("modelo")[cols].agg(lambda s: s.max() - s.min()).max(axis=1)
    t2 = qual[qual.device == "cpu"].groupby("modelo")[cols].first().reindex(ORDEM)
    if t2.isna().all(axis=None):
        t2 = qual.groupby("modelo")[cols].first().reindex(ORDEM)
    t2["fpr_sem_pluma"] = t2["fpr_sem_pluma"] * 1e3
    t2.index = [NOMES[m] for m in t2.index]
    t2.columns = ["F1 Global", "F1 Fortes", "F1 Fracas", "AUPRC", "IoU", "FPR s/ pluma (1e-3)"]
    out.append("## Tabela 2 - Qualidade (validacao oficial, valores da CPU)\n\n" + md(t2, floatfmt=".4f")
               + f"\n\nMaior variacao de qualquer metrica entre todas as execucoes (CPU, GPU e repeticoes) de um mesmo modelo: {var.max():.2e}")

    # Conferencia com o TCC / artigo
    conf = []
    for m in ORDEM:
        ref = ARTIGO_HYPER if m == "hyperstarcop" else TCC[m]
        ref = (ref[0], ref[1], ref[2], ref[4], ref[3], ref[5] * 1e3)  # mesma ordem de cols
        q = qual[qual.modelo == m][cols].iloc[0] if (qual.modelo == m).any() else None
        if q is None:
            continue
        conf.append([NOMES[m], "artigo" if m == "hyperstarcop" else "TCC"]
                    + [f"{q[c] * (1e3 if c == 'fpr_sem_pluma' else 1):.4f} / {r:.4f}" for c, r in zip(cols, ref)])
    out.append("## Conferencia da qualidade: este benchmark / referencia\n\n" + md(pd.DataFrame(
        conf, columns=["Modelo", "Ref."] + cols[:-1] + ["fpr_sem_pluma (1e-3)"]), index=False))

    # Tabela 3: throughput, potencia e energia GPU
    blocos = [("(a) Throughput (img/s)", "throughput_fps", 2),
              ("(b) Potencia media GPU - NVML (W)", "gpu_potencia_media_w", 1),
              ("(c) Energia por imagem GPU - NVML (J/img)", "gpu_energia_por_inferencia_j", 3),
              ("(d) Potencia media pacote CPU - RAPL (W)", "cpu_potencia_media_w", 1),
              ("(e) Energia por imagem pacote CPU - RAPL (J/img)", "cpu_energia_por_inferencia_j", 3),
              ("(f) Energia por imagem CPU+GPU (J/img)", "cpu_gpu_energia_por_inferencia_j", 3)]
    for titulo, col, casas in blocos:
        if col not in perf or perf[col].isna().all():
            out.append(f"## Tabela 3{titulo}\n\nIndisponivel nesta maquina (contador nao acessivel).")
            continue
        tab = {}
        for modo in ("end_to_end", "model_only"):
            for dev in ("cpu", "cuda"):
                if col.startswith("gpu_") and dev == "cpu":
                    continue
                if col.startswith("cpu_gpu_") and dev == "cpu":
                    continue
                sub = perf[(perf.modo == modo) & (perf.device == dev)]
                tab[f"{'E2E' if modo == 'end_to_end' else 'Model-only'} {dev.upper().replace('CUDA', 'GPU')}"] = {
                    NOMES[m]: ms(sub[sub.modelo == m][col], casas) for m in ORDEM if (sub.modelo == m).any()}
        out.append(f"## Tabela 3{titulo} - media ± desvio amostral\n\n" + md(pd.DataFrame(tab)))

    # Tabela 4: tempo por etapa E2E
    for dev in ("cpu", "cuda"):
        sub = perf[(perf.modo == "end_to_end") & (perf.device == dev)]
        g = sub.groupby("modelo")[["leitura_media_ms", "preprocess_media_ms", "modelo_estagio",
                                    "postprocess_media_ms", "latencia_media_por_imagem_ms"]].mean().reindex(ORDEM)
        g["Leit. (%)"] = 100 * g["leitura_media_ms"] / g["latencia_media_por_imagem_ms"]
        g.columns = ["Leit.", "Norm.", "Modelo", "Thr.", "Total", "Leit. (%)"]
        g.index = [NOMES[m] for m in g.index]
        dp = sub.groupby("modelo")[["leitura_media_ms", "preprocess_media_ms", "modelo_estagio",
                                     "postprocess_media_ms", "latencia_media_por_imagem_ms"]].std(ddof=1).max().max()
        out.append(f"## Tabela 4 - Tempo por etapa E2E, {dev.upper().replace('CUDA', 'GPU')} (ms/img, media de 3)\n\n"
                   + md(g, floatfmt=".1f") + f"\n\nMaior desvio padrao entre repeticoes: {dp:.1f} ms")

    texto = "\n\n".join(out)
    (AQUI / "TABELAS_RESULTADOS.md").write_text(texto, encoding="utf-8")
    perf.to_csv(AQUI / "consolidado_desempenho.csv", index=False)
    qual.to_csv(AQUI / "consolidado_qualidade.csv", index=False)
    print(texto)


if __name__ == "__main__":
    main()
