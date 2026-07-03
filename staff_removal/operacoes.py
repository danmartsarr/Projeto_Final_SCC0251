# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Operacoes de pixel do zero: morfologia, componentes conexos e pos-processamento."""

import numpy as np


# --- Morfologia 

# Cria um elemento estruturante horizontal de 1 linha por N colunas
def elemento_horizontal(comprimento):
    return np.ones((1, max(int(comprimento), 1)), dtype=np.uint8)


# Cria um elemento estruturante retangular preenchido
def elemento_retangular(altura, largura):
    return np.ones((max(int(altura), 1), max(int(largura), 1)), dtype=np.uint8)


# Lista os deslocamentos (dy,dx) dos elementos ativos, relativos ao centro
def _offsets(elemento):
    elemento = np.asarray(elemento, dtype=bool)
    cy, cx = (np.array(elemento.shape) - 1) // 2
    ys, xs = np.where(elemento)
    return list(zip((ys - cy).tolist(), (xs - cx).tolist()))


# Desloca a imagem por (dy,dx) preenchendo a borda com um valor fixo
def _deslocar(imagem, dy, dx, preencher):
    saida = np.full_like(imagem, preencher)
    h, w = imagem.shape
    # Intervalo de origem e destino apos o deslocamento.
    y0o, y1o = max(0, -dy), min(h, h - dy)
    x0o, x1o = max(0, -dx), min(w, w - dx)
    y0d, y1d = max(0, dy), min(h, h + dy)
    x0d, x1d = max(0, dx), min(w, w + dx)
    if y0o < y1o and x0o < x1o:
        saida[y0d:y1d, x0d:x1d] = imagem[y0o:y1o, x0o:x1o]
    return saida


# Erode a imagem binaria pelo elemento estruturante
def erosao(imagem, elemento):
    img = np.asarray(imagem, dtype=np.uint8)
    saida = np.ones_like(img)
    for dy, dx in _offsets(elemento):
        # Fundo (1) fora da borda.
        saida &= _deslocar(img, -dy, -dx, preencher=1)
    return saida


# Dilata a imagem binaria pelo elemento estruturante
def dilatacao(imagem, elemento):
    img = np.asarray(imagem, dtype=np.uint8)
    saida = np.zeros_like(img)
    for dy, dx in _offsets(elemento):
        saida |= _deslocar(img, dy, dx, preencher=0)
    return saida


# Erosao seguida de dilatacao pelo mesmo elemento
def abertura(imagem, elemento):
    return dilatacao(erosao(imagem, elemento), elemento)


# Dilatacao seguida de erosao pelo mesmo elemento
def fechamento(imagem, elemento):
    return erosao(dilatacao(imagem, elemento), elemento)


# --- Componentes conexos 
class _UnionFind:
    """Estrutura union-find para unir rotulos equivalentes."""

    # Inicializa a floresta com o rotulo 0 reservado ao fundo
    def __init__(self):
        self.pai = [0]  # o rotulo 0 e reservado para o fundo

    # Cria um novo rotulo e o retorna
    def novo(self):
        self.pai.append(len(self.pai))
        return len(self.pai) - 1

    # Retorna a raiz do conjunto de x com compressao de caminho
    def encontrar(self, x):
        raiz = x
        while self.pai[raiz] != raiz:
            raiz = self.pai[raiz]
        while self.pai[x] != raiz:
            self.pai[x], x = raiz, self.pai[x]
        return raiz

    # Une os conjuntos de a e b
    def unir(self, a, b):
        ra, rb = self.encontrar(a), self.encontrar(b)
        if ra != rb:
            self.pai[max(ra, rb)] = min(ra, rb)


# Rotula os componentes conexos de tinta 
def rotular(imagem, conectividade=8):
    img = np.asarray(imagem, dtype=np.uint8)
    h, w = img.shape
    rotulos = np.zeros((h, w), dtype=np.int32)
    uf = _UnionFind()
    ys, xs = np.where(img > 0)
    # Primeira vez: atribui rotulos provisorios usando vizinhos ja visitados.
    for y, x in zip(ys.tolist(), xs.tolist()):
        vizinhos = []
        if x > 0 and rotulos[y, x - 1]:
            vizinhos.append(rotulos[y, x - 1])
        if y > 0 and rotulos[y - 1, x]:
            vizinhos.append(rotulos[y - 1, x])
        if conectividade == 8 and y > 0:
            if x > 0 and rotulos[y - 1, x - 1]:
                vizinhos.append(rotulos[y - 1, x - 1])
            if x < w - 1 and rotulos[y - 1, x + 1]:
                vizinhos.append(rotulos[y - 1, x + 1])
        if not vizinhos:
            rotulos[y, x] = uf.novo()
        else:
            m = min(vizinhos)
            rotulos[y, x] = m
            for v in vizinhos:
                uf.unir(m, v)
    # Seginda vez: substitui cada rotulo pela raiz e renumera densamente.
    if not ys.size:
        return rotulos, 0
    raizes = np.array([uf.encontrar(i) for i in range(len(uf.pai))], dtype=np.int32)
    mapa = raizes[rotulos]
    unicos = np.unique(mapa[mapa > 0])
    renum = np.zeros(int(mapa.max()) + 1, dtype=np.int32)
    renum[unicos] = np.arange(1, unicos.size + 1)
    rotulos = renum[mapa]
    return rotulos, int(unicos.size)


# Retorna um vetor com a area de cada rotulo de 1 a n
def areas_componentes(rotulos, n):
    return np.bincount(rotulos.ravel(), minlength=n + 1)[1:]


# --- Pos-processamento

# Reconecta hastes verticais cortadas pela remoção da pauta com fechamento vertical.
def reconectar(imagem, espessura, fator):
    altura = max(int(round(fator * espessura)) + 1, 3)
    return fechamento(imagem, elemento_retangular(altura, 1))


# Remove componentes conexos com area menor que o limiar
def descartar_residuos(imagem, area_minima, conectividade=8):
    img = np.asarray(imagem, dtype=np.uint8)
    rotulos, n = rotular(img, conectividade)
    if n == 0:
        return img
    areas = areas_componentes(rotulos, n)
    manter = np.zeros(n + 1, dtype=bool)
    manter[1:] = areas >= area_minima
    return manter[rotulos].astype(np.uint8)


# Reconecta tracos e descarta residuos pequenos apos a remocao da pauta
def pos_processar(imagem, area_minima, espessura, fator):
    fechada = reconectar(imagem, espessura, fator)
    return descartar_residuos(fechada, area_minima)
