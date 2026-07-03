# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Geracao de figuras do pipeline e de acuracia para o relatorio (matplotlib)."""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as cfg
from . import imagem as img
from . import metodos
from . import operacoes as op
from . import avaliacao as ev


# Retorna um recorte da imagem 
def _recorte(imagem, y0=200, altura=260, x0=200, largura=1200):
    return imagem[y0:y0 + altura, x0:x0 + largura]


# Salva figuras do perfil de projecao e do antes e depois de cada metodo
def salvar_figuras(escritor, pagina, bw_dir):
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    bw = img.carregar_binaria(img.caminho_imagem(cfg.BASE_DIR, bw_dir, escritor, pagina))
    nostaff = img.carregar_binaria(img.caminho_imagem(cfg.BASE_DIR, cfg.DIR_NOSTAFF, escritor, pagina))
    pauta = img.mascara_pauta(bw, nostaff)
    g = img.estimar_geometria(bw)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(g["perfil"], np.arange(g["perfil"].size), lw=0.6)
    ax.invert_yaxis()
    ax.set_xlabel("pixels de tinta por linha")
    ax.set_ylabel("linha (y)")
    ax.set_title("Perfil de projecao horizontal (esp=%d, dist=%d)" % (g["espessura"], g["espacamento"]))
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.OUT_DIR, "perfil_w-%02d_p%03d.png" % (escritor, pagina)), dpi=130)
    plt.close(fig)

    imgs = [("entrada (BW)", bw), ("simbolos (NoStaff)", nostaff), ("pauta (GT)", pauta)]
    for nome, funcao in metodos.METODOS.items():
        saida, _, _ = funcao(bw, g)
        final = op.pos_processar(saida, cfg.AREA_MINIMA_RESIDUO, g["espessura"], cfg.RECONEXAO_FATOR)
        imgs.append(("saida %s" % nome, final))
    n = len(imgs)
    fig, axes = plt.subplots(n, 1, figsize=(9, 1.6 * n))
    for ax, (titulo, im) in zip(axes, imgs):
        ax.imshow(_recorte(im), cmap="gray_r", interpolation="nearest", aspect="auto")
        ax.set_title(titulo, fontsize=8, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.OUT_DIR, "comparacao_w-%02d_p%03d.png" % (escritor, pagina)), dpi=130)
    plt.close(fig)


# Escolhe um recorte centrado numa regiao com pauta, para visualizacao
def _janela_pauta(bw, altura=300, largura=1500):
    linhas_tinta = np.where(bw.sum(axis=1) > 0)[0]
    y0 = int(np.percentile(linhas_tinta, 20)) if linhas_tinta.size else 0
    y0 = max(min(y0, bw.shape[0] - altura), 0)
    colunas_tinta = np.where(bw.sum(axis=0) > 0)[0]
    x0 = int(colunas_tinta.min()) + 40 if colunas_tinta.size else 0
    x0 = max(min(x0, bw.shape[1] - largura), 0)
    return y0, altura, x0, largura


# Salva um comparativo visual entrada, ground-truth e saidas dos tres metodos
def figura_qualitativa(escritor, pagina, out_dir, nome_arquivo="comparacao_metodos.png"):
    bw = img.carregar_binaria(img.caminho_imagem(cfg.BASE_DIR, cfg.DIR_BW, escritor, pagina))
    nostaff = img.carregar_binaria(img.caminho_imagem(cfg.BASE_DIR, cfg.DIR_NOSTAFF, escritor, pagina))
    pauta = img.mascara_pauta(bw, nostaff)
    g = img.estimar_geometria(bw)
    y0, h, x0, w = _janela_pauta(bw)
    rec = lambda im: im[y0:y0 + h, x0:x0 + w]

    paineis = [("entrada com pauta", bw), ("pauta (ground-truth)", pauta)]
    for nome, funcao in metodos.METODOS.items():
        saida, removidos, _ = funcao(bw, g)
        final = op.pos_processar(saida, cfg.AREA_MINIMA_RESIDUO, g["espessura"], cfg.RECONEXAO_FATOR)
        m = ev.metricas((bw & ~final).astype(np.uint8), pauta, nostaff)
        paineis.append(("saida %s (F=%.3f)" % (nome, m["F"]), final))

    n = len(paineis)
    fig, axes = plt.subplots(n, 1, figsize=(9, 1.5 * n))
    for ax, (titulo, im) in zip(axes, paineis):
        ax.imshow(rec(im), cmap="gray_r", interpolation="nearest", aspect="auto")
        ax.set_title(titulo, fontsize=9, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Escritor %02d, pagina %03d" % (escritor, pagina), fontsize=10)
    fig.tight_layout()
    destino = os.path.join(out_dir, nome_arquivo)
    fig.savefig(destino, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return destino


# Le o CSV e agrupa por metodo, para o grafico de dispersao
def _ler_rev_preserv_por_metodo(csv_path):
    por_metodo = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if not r["metodo"]:
                continue
            por_metodo.setdefault(r["metodo"], []).append(
                (float(r["Revocacao"]), float(r["Preservacao"])))
    return por_metodo


# Salva o grafico de dispersao revocacao x preservacao 
def figura_scatter(csv_path, out_dir):
    por_metodo = _ler_rev_preserv_por_metodo(csv_path)
    ordem = ["morfologia", "stable_paths", "hough"]
    rotulos = {"morfologia": "Morfologia", "stable_paths": "Caminhos estaveis", "hough": "Hough"}
    cores = {"morfologia": "#1f6fb0", "stable_paths": "#2e846a", "hough": "#b0442c"}
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in ["hough", "morfologia", "stable_paths"]:
        if m not in por_metodo:
            continue
        pts = np.array(por_metodo[m])
        alpha = 0.25 if m == "hough" else 0.45
        ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=alpha, c=cores[m],
                   edgecolors="none", label=rotulos[m])
    handles, labels = ax.get_legend_handles_labels()
    ordem_leg = [labels.index(rotulos[m]) for m in ordem if rotulos[m] in labels]
    handles = [handles[i] for i in ordem_leg]; labels = [labels[i] for i in ordem_leg]
    ax.set_xlabel("Revocacao (fracao da pauta removida)")
    ax.set_ylabel("Preservacao de simbolo")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0.3, 1.02)
    ax.set_title("Compromisso remocao x preservacao (%d imagens/metodo)" % len(next(iter(por_metodo.values()))))
    ax.grid(ls=":", alpha=0.5)
    ax.legend(handles, labels, loc="lower left", framealpha=0.9, markerscale=1.6)
    fig.tight_layout()
    destino = os.path.join(out_dir, "scatter_revocacao_preservacao.png")
    fig.savefig(destino, dpi=140)
    plt.close(fig)
    return destino


# Le o CSV de metricas e agrupa o F-measure por metodo
def _ler_f_por_metodo(csv_path):
    por_metodo = {}
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if not r["metodo"]:
                continue
            por_metodo.setdefault(r["metodo"], []).append(float(r["F"]))
    return por_metodo


# Salva um boxplot do F-measure por metodo sobre todas as imagens do CSV
def figura_boxplot(csv_path, out_dir):
    por_metodo = _ler_f_por_metodo(csv_path)
    ordem = ["morfologia", "stable_paths", "hough"]
    rotulos = {"morfologia": "Morfologia", "stable_paths": "Caminhos estaveis", "hough": "Hough"}
    dados = [por_metodo[m] for m in ordem if m in por_metodo]
    nomes = [rotulos[m] for m in ordem if m in por_metodo]
    fig, ax = plt.subplots(figsize=(6, 4))
    flierprops = dict(marker=".", markersize=2.5, markerfacecolor="0.45",
                      markeredgecolor="none", alpha=0.3)
    ax.boxplot(dados, tick_labels=nomes, showmeans=True, flierprops=flierprops)
    ax.set_ylabel("F-measure")
    ax.set_ylim(0, 1.02)
    ax.set_title("Distribuicao do F-measure por metodo (%d imagens)" % len(dados[0]))
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    destino = os.path.join(out_dir, "boxplot_fmeasure.png")
    fig.savefig(destino, dpi=140)
    plt.close(fig)
    return destino
