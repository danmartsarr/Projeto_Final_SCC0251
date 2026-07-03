# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Os tres metodos de remocao de pauta (morfologia, Hough, caminhos estaveis) e a interface METODOS."""

import numpy as np

from . import config as cfg
from . import operacoes as op


# --- Metodo 1: morfologia 

# Remove a pauta por abertura com elemento estruturante horizontal
def remover_morfologia(imagem, geometria):
    comprimento = max(cfg.MORFO_FATOR_SE * geometria["espacamento"], 3)
    se = op.elemento_horizontal(comprimento)
    pauta = op.abertura(imagem, se)  # estruturas horizontais = linhas de pauta
    img = np.asarray(imagem, dtype=np.uint8)
    removidos = (img & pauta).astype(np.uint8)
    saida = (img & ~pauta).astype(np.uint8)
    return saida, removidos, None


# -- Metodo 2: Transformada de Hough 

# Gera o vetor de angulos theta (radianos) na faixa 90 +/- delta
def _thetas(delta_graus, passo_graus):
    graus = np.arange(90.0 - delta_graus, 90.0 + delta_graus + 1e-9, passo_graus)
    return np.deg2rad(graus)


# Acumula votos (rho,theta) dos pixels de tinta para retas quase horizontais
def transformada_hough(imagem, delta_graus=5.0, passo_graus=0.5):
    img = np.asarray(imagem, dtype=np.uint8)
    h, w = img.shape
    ys, xs = np.where(img > 0)
    thetas = _thetas(delta_graus, passo_graus)
    cos, sin = np.cos(thetas), np.sin(thetas)
    diag = int(np.ceil(np.hypot(h, w)))
    acumulador = np.zeros((2 * diag + 1, thetas.size), dtype=np.int32)
    # Para cada theta, vota o rho de todos os pixels de tinta de uma vez.
    for j in range(thetas.size):
        rho = np.round(xs * cos[j] + ys * sin[j]).astype(np.int64) + diag
        acumulador[:, j] += np.bincount(rho, minlength=2 * diag + 1)
    return acumulador, thetas, diag


# Extrai retas (rho,theta) como maximos do acumulador 
def detectar_retas(acumulador, thetas, diag, limiar_votos, dist_min_rho):
    candidatos = np.argwhere(acumulador >= limiar_votos)
    if candidatos.size == 0:
        return []
    votos = acumulador[candidatos[:, 0], candidatos[:, 1]]
    ordem = np.argsort(-votos)
    candidatos = candidatos[ordem]
    retas = []
    ocupados = []  # (rho_real, theta) ja escolhidos, para 
    for ri, tj in candidatos:
        rho = ri - diag
        theta = thetas[tj]
        if any(abs(rho - r) < dist_min_rho for r, _ in ocupados):
            continue
        ocupados.append((rho, theta))
        retas.append((float(rho), float(theta)))
    return retas


# Marca as bandas verticais de espessura dada ao longo de cada reta
def mascara_das_retas(shape, retas, espessura):
    h, w = shape
    banda = np.zeros((h, w), dtype=np.uint8)
    metade = max(espessura // 2, 1)
    xs = np.arange(w)
    for rho, theta in retas:
        cos, sin = np.cos(theta), np.sin(theta)
        if abs(sin) < 1e-6:
            continue
        ys_linha = (rho - xs * cos) / sin
        base = np.round(ys_linha).astype(np.int64)
        for off in range(-metade, metade + 1):
            yy = base + off
            valido = (yy >= 0) & (yy < h)
            banda[yy[valido], xs[valido]] = 1
    return banda


# Remove a pauta detectando retas por Hough e apagando suas bandas
def remover_hough(imagem, geometria):
    img = np.asarray(imagem, dtype=np.uint8)
    h, w = img.shape
    acumulador, thetas, diag = transformada_hough(
        img, cfg.HOUGH_DELTA_GRAUS, cfg.HOUGH_PASSO_THETA)
    limiar = max(int(cfg.HOUGH_LIMIAR_FRAC * w), 1)
    dist_min = max(geometria["espessura"], geometria["espacamento"] // 3, 2)
    retas = detectar_retas(acumulador, thetas, diag, limiar, dist_min)
    banda = mascara_das_retas((h, w), retas, geometria["espessura"] + 2)
    removidos = (img & banda).astype(np.uint8)
    saida = (img & ~banda).astype(np.uint8)
    return saida, removidos, retas


# --- Metodo 3: caminhos estaveis 

CUSTO_FUNDO = 8.0      # custo de atravessar um pixel de fundo
CUSTO_TINTA = 1.0      # custo de atravessar um pixel de tinta
PENALIDADE_DIAG = 2.0  # penalidade extra por passo diagonal, assim mantem o caminho na horizontal


# Constroi o custo por pixel: baixo na tinta, alto no fundo
def _mapa_de_custos(imagem):
    img = np.asarray(imagem, dtype=bool)
    return np.where(img, CUSTO_TINTA, CUSTO_FUNDO).astype(np.float64)


# Acha o caminho de menor custo da coluna esquerda a direita por DP
def _caminho_minimo(custo):
    h, w = custo.shape
    dist = np.full((h, w), np.inf)
    veio = np.zeros((h, w), dtype=np.int8)  # -1 subiu, 0 reto, +1 desceu
    dist[:, 0] = custo[:, 0]
    for x in range(1, w):
        prev = dist[:, x - 1]
        # Tres origens possiveis para chegar na linha y da coluna x.
        reto = prev
        desce = np.concatenate(([np.inf], prev[:-1])) + PENALIDADE_DIAG  # veio de y-1
        sobe = np.concatenate((prev[1:], [np.inf])) + PENALIDADE_DIAG     # veio de y+1
        opcoes = np.stack([sobe, reto, desce])
        melhor = np.argmin(opcoes, axis=0)
        dist[:, x] = opcoes[melhor, np.arange(h)] + custo[:, x]
        veio[:, x] = np.where(melhor == 0, 1, np.where(melhor == 2, -1, 0))
    # Termina no pixel de menor custo total na ultima coluna.
    y_fim = int(np.argmin(dist[:, w - 1]))
    caminho = np.empty(w, dtype=np.int64)
    y = y_fim
    for x in range(w - 1, -1, -1):
        caminho[x] = y
        if x > 0:
            y = y + int(veio[y, x])  # origem na coluna anterior = y + delta
    return caminho, float(dist[y_fim, w - 1])


# Agrupa cada k colunas somando os custos, para uma DP mais rapida
def _custo_subamostrado(custo, k):
    h, w = custo.shape
    w_pad = ((w + k - 1) // k) * k
    if w_pad != w:
        pad = np.full((h, w_pad - w), CUSTO_FUNDO)
        custo = np.concatenate([custo, pad], axis=1)
    return custo.reshape(h, w_pad // k, k).sum(axis=2)


# Interpola o caminho grosso de volta para a largura total da imagem
def _expandir_caminho(caminho_ds, k, w):
    centros = np.arange(caminho_ds.size) * k + (k - 1) / 2.0
    cheio = np.interp(np.arange(w), centros, caminho_ds)
    return np.round(cheio).astype(np.int64)


# Caminho de menor custo com DP em colunas subamostradas por fator k
def _caminho_minimo_rapido(custo, k):
    if k <= 1:
        return _caminho_minimo(custo)[0]
    w = custo.shape[1]
    caminho_ds, _ = _caminho_minimo(_custo_subamostrado(custo, k))
    return _expandir_caminho(caminho_ds, k, w)


# Fracao de pixels do caminho que caem sobre tinta
def _fracao_tinta(imagem, caminho):
    img = np.asarray(imagem, dtype=bool)
    xs = np.arange(img.shape[1])
    return float(img[caminho, xs].mean())


# Extrai caminhos estaveis como linhas de pauta e apaga suas bandas
def _remover_caminhos_estaveis(imagem, geometria, frac_min, max_linhas, subamostra):
    img = np.asarray(imagem, dtype=np.uint8)
    h, w = img.shape
    trabalho = _mapa_de_custos(img)  
    banda = np.zeros((h, w), dtype=np.uint8)
    metade = max(geometria["espessura"] // 2, 1)
    if max_linhas is None:
        max_linhas = 400 
    xs = np.arange(w)
    retas = []
    for _ in range(max_linhas):
        caminho = _caminho_minimo_rapido(trabalho, subamostra)
        if _fracao_tinta(img, caminho) < frac_min:
            break  
        retas.append(caminho)
        for off in range(-metade, metade + 1):
            yy = caminho + off
            valido = (yy >= 0) & (yy < h)
            banda[yy[valido], xs[valido]] = 1
            trabalho[yy[valido], xs[valido]] = CUSTO_FUNDO  
    removidos = (img & banda).astype(np.uint8)
    saida = (img & ~banda).astype(np.uint8)
    return saida, removidos, retas


# Remove a pauta por rastreamento de caminhos estaveis
def remover_stable_paths(imagem, geometria):
    return _remover_caminhos_estaveis(imagem, geometria, cfg.STABLE_FRAC_MIN,
                                      max_linhas=None, subamostra=cfg.STABLE_SUBAMOSTRA)


# --- Interface 

METODOS = {
    "morfologia": remover_morfologia,
    "hough": remover_hough,
    "stable_paths": remover_stable_paths,
}
