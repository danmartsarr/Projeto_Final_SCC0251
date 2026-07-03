# Daniel Martins Arrais
# Numero USP: 11819445
# SCC0251 - Processamento de Imagens

"""Avaliacao pixel a pixel da remocao de pauta contra o ground-truth."""

import numpy as np


# Calcula VP, FP, FN, precisao, revocacao, F-measure e preservacao de simbolo
def metricas(removidos, mascara_pauta, mascara_simbolo):
    removidos = np.asarray(removidos, dtype=bool)
    pauta = np.asarray(mascara_pauta, dtype=bool)
    simbolo = np.asarray(mascara_simbolo, dtype=bool)
    vp = int((removidos & pauta).sum())      # removidos que sao pauta verdadeira
    fp = int((removidos & simbolo).sum())    # removidos que sao simbolo
    fn = int((~removidos & pauta).sum())     # pauta verdadeira nao removida
    n_simbolo = int(simbolo.sum())           # total de pixels de simbolo
    precisao = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    revocacao = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    f = (2 * precisao * revocacao / (precisao + revocacao)
         if (precisao + revocacao) > 0 else 0.0)
    
    # Preservacao de simbolo: fracao dos pixels de simbolo mantidos (1 - FP/N_simbolo).
    preservacao = (n_simbolo - fp) / n_simbolo if n_simbolo > 0 else 1.0
    return {"VP": vp, "FP": fp, "FN": fn, "N_simbolo": n_simbolo,
            "Precisao": precisao, "Revocacao": revocacao, "F": f,
            "Preservacao": preservacao}


# Agrega uma lista de metricas retornando media e desvio padrao por campo
def agregar(lista_metricas):
    if not lista_metricas:
        return {}
    campos = ["Precisao", "Revocacao", "F", "Preservacao"]
    agg = {}
    for c in campos:
        vals = np.array([m[c] for m in lista_metricas], dtype=float)
        agg[c] = {"media": float(vals.mean()), "desvio": float(vals.std())}
    return agg
