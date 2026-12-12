"""Eixo 3 (notebook 03): a rede C treinada com ruído gaussiano sintético, em vez do ruído real.

`python src/generalizacao.py` treina o que faltar e guarda em resultados/; o notebook só lê.
"""
import json

import numpy as np
import pandas as pd
import torch

from dados import RESULTADOS, metadados, ruido_gaussiano, sal_pimenta
from treino import DEVICE, PESOS, carregar_pesos, restaurar, treinar
from util import SEED
from validacao import carregar_desenvolvimento

CACHE = RESULTADOS / "03_cv"
SIGMA = 0.1                 # desvio do ruído real medido no notebook 00 (0,0948), arredondado
SIGMAS_TESTE = (0.05, 0.1, 0.2, 0.3)  # 0,5x, 1x, 2x e 3x o σ de treino
EPOCAS, PACIENCIA = 150, 12  # os mesmos da validação longa do notebook 02
SEED_VAL, SEED_TESTE = SEED, SEED + 1  # ruídos fixos e diferentes para parar o treino e para avaliar
C = json.loads((RESULTADOS / "02_finais.json").read_text())["final_C_42"]["cfg"]
REDES = {"fixo": {**C, "sigma_min": SIGMA, "sigma_max": SIGMA},
         "mistura": {**C, "sigma_min": 0.0, "sigma_max": 2 * SIGMA}}  # média da faixa = SIGMA


def paginas():
    """Desenvolvimento: as 112 limpas por id, o fold de cada id, e um id por página distinta.

    A mesma página limpa aparece com os 4 tipos de sujeira (notebook 00), então há 28 páginas distintas.
    """
    pares, fold = carregar_desenvolvimento()
    limpas = {i: y for i, (_, y) in pares.items()}
    meta = metadados(limpas)
    unicas = meta.reset_index().groupby(["fonte", "texto"]).id.min().tolist()
    return limpas, fold, unicas


def com_ruido(limpas, ids, cfg, seed):
    """Pares (ruidosa, limpa) com ruído fixo, σ sorteado por página na faixa de treino da rede."""
    rng = np.random.default_rng(seed)
    return {i: (ruido_gaussiano(limpas[i], rng.uniform(cfg["sigma_min"], cfg["sigma_max"]), rng), limpas[i])
            for i in ids}


def treinar_folds(nome, cfg, treinar_se_faltar=True):
    """Validação cruzada nos mesmos 5 folds: treina com as limpas dos outros folds, para pelo fold de fora."""
    limpas, fold, unicas = paginas()
    CACHE.mkdir(parents=True, exist_ok=True)
    saida = []
    for k in sorted(fold.unique()):
        arq, pt = CACHE / f"{nome}_fold-{k}.json", PESOS / f"03_{nome}_fold-{k}.pt"
        if not arq.exists() or not pt.exists():
            if not treinar_se_faltar:
                raise FileNotFoundError(f"{arq.name}: rode `python src/generalizacao.py`")
            # treino: os 4 ids de cada página, como no notebook 02, para a época ter o mesmo tamanho
            treino = {i: (y, y) for i, y in limpas.items() if fold[i] != k}
            val = com_ruido(limpas, [i for i in unicas if fold[i] == k], cfg, SEED_VAL)
            modelo, hist = treinar(cfg, treino, val, EPOCAS, PACIENCIA)
            torch.save(modelo.state_dict(), pt)
            arq.write_text(json.dumps({"cfg": cfg, "fold": int(k), **hist}))
            print(f"{nome} fold {k}: {hist['melhor']:.4f} (época {hist['melhor_epoca']}, {hist['segundos']:.0f} s)",
                  flush=True)
            if DEVICE.type == "mps":
                torch.mps.empty_cache()
        saida.append(json.loads(arq.read_text()))
    return saida


def densidade_equivalente(limpas, sigma, seed=SEED_TESTE):
    """Densidade de sal e pimenta com o mesmo erro quadrático médio na entrada que o ruído gaussiano de σ.

    Um pixel y trocado por 0 ou 1 erra y² ou (1 - y)², então o MSE vale densidade/2 · média(y² + (1 - y)²).
    """
    rng = np.random.default_rng(seed)
    mse = np.mean([np.mean((ruido_gaussiano(y, sigma, rng) - y) ** 2) for y in limpas])
    return float(2 * mse / np.mean([np.mean(y ** 2 + (1 - y) ** 2) for y in limpas]))


def condicoes(densidades):
    return [("gaussiano", s) for s in SIGMAS_TESTE] + [("sal e pimenta", d) for d in densidades]


def entradas(limpas, ids, conds):
    """As entradas de avaliação: cada página com o ruído de cada condição, sempre da mesma semente."""
    rng = np.random.default_rng(SEED_TESTE)
    ruido = {"gaussiano": ruido_gaussiano, "sal e pimenta": sal_pimenta}
    return {(t, v, i): ruido[t](limpas[i], v, rng) for t, v in conds for i in ids}


def saidas_redes(nome, cfg, fold, ruidosas):
    """Saída de cada rede nas páginas do fold que ficou de fora do seu treino."""
    modelos = {k: carregar_pesos(cfg, f"03_{nome}_fold-{k}") for k in sorted(fold.unique())}
    return {c: restaurar(modelos[fold[c[2]]], x, cfg["perda"]) for c, x in ruidosas.items()}


if __name__ == "__main__":
    for n, c in REDES.items():
        r = treinar_folds(n, c)
        print(n, pd.Series([h["melhor"] for h in r]).describe()[["mean", "std"]].round(4).tolist())
