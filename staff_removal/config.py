# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Parametros de configuracao do pipeline de remocao de linhas de pauta."""

import os

_RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Base CVC-MUSCIMA e subdiretorios das representacoes
BASE_DIR = os.environ.get("CVCMUSCIMA_DIR", os.path.join(_RAIZ, "CVCMUSCIMA_WI", "CVCMUSCIMA_WI"))
DIR_BW = "PNG_GT_BW"            # entrada: binaria com pauta
DIR_NOSTAFF = "PNG_GT_NoStaff"  # ground-truth de simbolos
DIR_GRAY = "PNG_GT_Gray"        # tons de cinza 
OUT_DIR = os.path.join(_RAIZ, "saidas")

# Subconjunto avaliado e processos paralelos
N_ESCRITORES = 50
N_PAGINAS = 20
WORKERS = 4
SEED = 20250701

# Geometria de referencia, usada so quando a estimativa por imagem falha
ESPESSURA_REF = 6
ESPACAMENTO_REF = 29

# Parametros dos metodos e do pos-processamento
AREA_MINIMA_RESIDUO = 8    # descarta componentes conexos menores que isto
HOUGH_DELTA_GRAUS = 5.0    # faixa de theta em torno da horizontal
HOUGH_PASSO_THETA = 0.5
HOUGH_LIMIAR_FRAC = 0.25   # limiar de votos como fracao da largura
MORFO_FATOR_SE = 2         # comprimento do elemento em multiplos do espacamento
STABLE_FRAC_MIN = 0.5      # fracao minima de tinta para aceitar um caminho
STABLE_SUBAMOSTRA = 8      # subamostragem de colunas na DP dos caminhos estaveis
RECONEXAO_FATOR = 2.0      # altura do fechamento vertical em multiplos da espessura
