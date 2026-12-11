"""Avaliação e busca de parâmetros nos folds de desenvolvimento. O teste nunca passa por aqui."""
from itertools import product

import numpy as np
import pandas as pd

from dados import carregar, carregar_folds
from metricas import rmse


def carregar_desenvolvimento():
    """Pares (suja, limpa) por id, e o fold (1 a 5) de cada id."""
    fold = {i: k for k, ids in enumerate(carregar_folds(), 1) for i in ids}
    return {i: (carregar("train", i), carregar("train_cleaned", i)) for i in fold}, pd.Series(fold)


def rmse_por_documento(metodo, pares):
    return pd.Series({i: rmse(metodo(x), y) for i, (x, y) in pares.items()})


def buscar(funcao, grade, pares, fold):
    """Avalia funcao(x, **parametros) em todas as combinações da grade.

    Devolve uma linha por combinação, da melhor para a pior: parâmetros, RMSE médio de
    cada fold, e a média e o desvio-padrão entre folds.
    """
    linhas = []
    for valores in product(*grade.values()):
        p = dict(zip(grade, valores))
        por_fold = rmse_por_documento(lambda x: funcao(x, **p), pares).groupby(fold).mean()
        linhas.append({**p, **{f"fold {k}": v for k, v in por_fold.items()},
                       "media": por_fold.mean(), "desvio": por_fold.std()})
    return pd.DataFrame(linhas).sort_values("media", ignore_index=True)


def ler_busca(tabela, grade):
    """Melhor combinação, parâmetros na borda da grade e empates (regra de um erro-padrão)."""
    melhor = tabela.iloc[0]
    folds = [c for c in tabela if c.startswith("fold ")]
    limite = melhor["media"] + melhor["desvio"] / np.sqrt(len(folds))
    # escolhendo com 4 folds e avaliando no que ficou de fora: a estimativa é otimista?
    fora = [tabela.loc[tabela[[g for g in folds if g != f]].mean(axis=1).idxmin(), f] for f in folds]
    return {
        "parametros": {p: grade[p][grade[p].index(melhor[p])] for p in grade},
        "borda": [p for p, v in grade.items() if len(v) > 2 and melhor[p] in (v[0], v[-1])],
        "empates": int((tabela["media"] <= limite).sum()) - 1,
        "media": melhor["media"], "desvio": melhor["desvio"], "fold de fora": float(np.mean(fora)),
    }
