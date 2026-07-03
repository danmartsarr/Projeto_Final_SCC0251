# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Avalia os tres metodos e grava saidas/metricas.csv."""

import csv
import os
import time
from multiprocessing import Pool

import numpy as np

from . import config as cfg
from . import imagem as img
from . import metodos
from . import operacoes as op
from . import avaliacao as ev


# Roda os tres metodos sobre uma imagem e retorna as metricas por metodo
def processar_imagem(escritor, pagina):
    bw = img.carregar_binaria(img.caminho_imagem(cfg.BASE_DIR, cfg.DIR_BW, escritor, pagina))
    nostaff = img.carregar_binaria(img.caminho_imagem(cfg.BASE_DIR, cfg.DIR_NOSTAFF, escritor, pagina))
    ok, viol = img.verificar_subconjunto(bw, nostaff)
    if not ok:
        raise ValueError("NoStaff nao e subconjunto de BW em w-%02d/p%03d (%d violacoes)"
                         % (escritor, pagina, viol))
    pauta = img.mascara_pauta(bw, nostaff)
    g = img.estimar_geometria(bw)
    resultados = {}
    for nome, funcao in metodos.METODOS.items():
        saida, _, _ = funcao(bw, g)
        final = op.pos_processar(saida, cfg.AREA_MINIMA_RESIDUO, g["espessura"], cfg.RECONEXAO_FATOR)
        removidos = (bw & ~final).astype(np.uint8)  
        resultados[nome] = ev.metricas(removidos, pauta, nostaff)
    return resultados


# Processa uma imagem num worker e retorna as metricas 
def _worker(par):
    w, p = par
    try:
        return (w, p, processar_imagem(w, p), None)
    except Exception as e:  # registra e segue para a proxima imagem
        return (w, p, None, "%s: %s" % (type(e).__name__, e))


# Formata a tabela agregada de metricas por metodo em texto
def _tabela(agregados, n):
    linhas = ["=== Metricas agregadas (media +- desvio) sobre %d imagens ===" % n,
              "metodo        Precisao        Revocacao       F-measure       Preservacao",
              "-" * 74]
    for nome, agg in agregados.items():
        linhas.append("%-12s  %.3f+-%.3f   %.3f+-%.3f   %.3f+-%.3f   %.3f+-%.3f" % (
            nome,
            agg["Precisao"]["media"], agg["Precisao"]["desvio"],
            agg["Revocacao"]["media"], agg["Revocacao"]["desvio"],
            agg["F"]["media"], agg["F"]["desvio"],
            agg["Preservacao"]["media"], agg["Preservacao"]["desvio"]))
    return "\n".join(linhas)


# Avalia a base inteira em paralelo, grava o CSV e imprime a tabela agregada
def main():
    subconjunto = [(w, p) for w in range(1, cfg.N_ESCRITORES + 1)
                   for p in range(1, cfg.N_PAGINAS + 1)]
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    destino = os.path.join(cfg.OUT_DIR, "metricas.csv")
    por_metodo = {nome: [] for nome in metodos.METODOS}
    n = len(subconjunto)
    t0 = time.time()
    print("Avaliando %d imagens com %d processos..." % (n, cfg.WORKERS), flush=True)
    with open(destino, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["escritor", "pagina", "metodo", "VP", "FP", "FN", "N_simbolo",
                     "Precisao", "Revocacao", "F", "Preservacao", "erro"])
        with Pool(processes=cfg.WORKERS, maxtasksperchild=2) as pool:
            for i, (w, p, res, err) in enumerate(pool.imap_unordered(_worker, subconjunto), 1):
                if err is not None:
                    wr.writerow([w, p, "", "", "", "", "", "", "", "", "", err])
                    print("ERRO w-%02d p%03d: %s" % (w, p, err), flush=True)
                else:
                    for nome, m in res.items():
                        por_metodo[nome].append(m)
                        wr.writerow([w, p, nome, m["VP"], m["FP"], m["FN"], m["N_simbolo"],
                                     "%.6f" % m["Precisao"], "%.6f" % m["Revocacao"],
                                     "%.6f" % m["F"], "%.6f" % m["Preservacao"], ""])
                f.flush()
                if i % 10 == 0 or i == n:
                    print("progresso %d/%d  (%.1f min)" % (i, n, (time.time() - t0) / 60.0), flush=True)
    agregados = {nome: ev.agregar(lst) for nome, lst in por_metodo.items() if lst}
    print("\n" + _tabela(agregados, len(por_metodo[next(iter(metodos.METODOS))])), flush=True)
    print("CSV salvo em %s" % destino, flush=True)


if __name__ == "__main__":
    main()
