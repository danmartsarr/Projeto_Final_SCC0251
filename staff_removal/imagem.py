# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Leitura, escrita e medicao da imagem: PNG, mascara de pauta e geometria (tinta=1, fundo=0)."""

import os
import numpy as np
from PIL import Image

from . import config as cfg


# --- Leitura, escrita e mascara

# Le um PNG binario e retorna a imagem com tinta=1 e fundo=0
def carregar_binaria(caminho):
    if not os.path.isfile(caminho):
        raise FileNotFoundError("Arquivo nao encontrado: %s" % caminho)
    img = Image.open(caminho).convert("1")
    arr = np.asarray(img, dtype=bool)
    if arr.sum() > arr.size // 2:
        arr = ~arr
    return arr.astype(np.uint8)


# Salva um array binario (tinta=1) como PNG modo 1
def salvar_binaria(caminho, imagem):
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    arr = (np.asarray(imagem) > 0)
    Image.fromarray(arr).save(caminho)


# Deriva a mascara de pixels de pauta como BW AND NOT NoStaff
def mascara_pauta(bw, nostaff):
    bw = np.asarray(bw, dtype=bool)
    nostaff = np.asarray(nostaff, dtype=bool)
    return (bw & ~nostaff).astype(np.uint8)


# Verifica se NoStaff e subconjunto de BW e conta violacoes
def verificar_subconjunto(bw, nostaff):
    bw = np.asarray(bw, dtype=bool)
    nostaff = np.asarray(nostaff, dtype=bool)
    violacoes = int((nostaff & ~bw).sum())
    return violacoes == 0, violacoes


# Monta o caminho de um PNG a partir de escritor e pagina
def caminho_imagem(base_dir, subdir, escritor, pagina):
    return os.path.join(base_dir, subdir, "w-%02d" % escritor, "p%03d.png" % pagina)


# --- Geometria da pauta --------------------------------------------------------

# Soma os pixels de tinta por linha da imagem
def perfil_projecao_horizontal(imagem):
    return np.asarray(imagem, dtype=np.int64).sum(axis=1)


# Estima o espacamento como o maximo global da autocorrelacao na faixa plausivel
def _espacamento_por_autocorrelacao(perfil, lo=10, hi=70, prominencia=0.02):
    x = perfil.astype(float) - perfil.astype(float).mean()
    if not np.any(x):
        return None
    ac = np.correlate(x, x, mode="full")[x.size - 1:]
    ac = ac / ac[0]
    hi = min(hi, ac.size - 1)
    l = lo + int(np.argmax(ac[lo:hi]))
    if l <= lo or l >= hi - 1:
        return None
    if not (ac[l - 1] < ac[l] >= ac[l + 1]):
        return None
    if ac[l] - ac[lo:l].min() < prominencia:
        return None
    return l


# Retorna centros e larguras a meia altura das corridas de pico do perfil
def _picos_do_perfil(perfil, frac=0.4):
    picos = perfil >= frac * perfil.max()
    padded = np.concatenate(([0], picos.view(np.int8), [0]))
    diff = np.diff(padded)
    inicios = np.where(diff == 1)[0]
    fins = np.where(diff == -1)[0]
    centros = (inicios + fins - 1) / 2.0
    larguras = fins - inicios
    return centros, larguras


# Estima a espessura pela mediana das larguras de picos
def _espessura_dos_picos(perfil, espacamento):
    _, larguras = _picos_do_perfil(perfil)
    validas = larguras[larguras <= max(espacamento // 2, 2)]
    if validas.size == 0:
        return None
    return int(round(np.median(validas)))


# Estima espessura da linha e espacamento dentro da pauta pelo perfil horizontal
def estimar_geometria(imagem):
    perfil = perfil_projecao_horizontal(imagem)
    centros, _ = _picos_do_perfil(perfil) if perfil.max() > 0 else (np.array([]), None)
    espacamento = _espacamento_por_autocorrelacao(perfil)
    fallback = espacamento is None
    if fallback:
        espacamento = cfg.ESPACAMENTO_REF
    espessura = _espessura_dos_picos(perfil, espacamento) if perfil.max() > 0 else None
    if espessura is None or espessura < 1:
        espessura = cfg.ESPESSURA_REF
    return {
        "espessura": int(espessura),
        "espacamento": int(espacamento),
        "perfil": perfil,
        "picos": centros.astype(np.int64),
        "fallback": fallback,
    }
