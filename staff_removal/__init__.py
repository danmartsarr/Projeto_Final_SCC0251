# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Remocao de linhas de pauta em partituras manuscritas (CVC-MUSCIMA)."""

from .metodos import METODOS, remover_morfologia, remover_hough, remover_stable_paths
from .avaliacao import metricas, agregar
from .imagem import carregar_binaria, mascara_pauta, estimar_geometria

__all__ = [
    "METODOS", "remover_morfologia", "remover_hough", "remover_stable_paths",
    "metricas", "agregar",
    "carregar_binaria", "mascara_pauta", "estimar_geometria",
]
