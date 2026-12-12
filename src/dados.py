"""Leitura das imagens e da divisão dos dados."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "data"
SPLIT = RAIZ / "splits" / "split.json"
RESULTADOS = RAIZ / "resultados"

TAMANHOS = ["pequena", "grande", "normal"]
FAMILIAS = ["romana", "sem serifa", "máquina"]
ESTILOS = ["itálico", "regular"]
RUIDOS = ["café", "dobra", "pegada", "amassado"]


def listar_ids(pasta="train"):
    return sorted(int(p.stem) for p in (DATA / pasta).glob("*.png"))


def carregar(pasta, i):
    """Imagem em tons de cinza, float32, na escala [0, 1]."""
    return np.asarray(Image.open(DATA / pasta / f"{i}.png").convert("L"), dtype=np.float32) / 255


def metadados(ids):
    """Fonte, texto e tipo de ruído de cada documento, deduzidos do id.

    Os ids seguem a ordem do corpus NoisyOffice: blocos de 12 por fonte e, dentro
    deles, 4 ruídos x 3 textos. O notebook 00 confere essa estrutura nas imagens.
    """
    linhas = []
    for i in ids:
        fonte, resto = divmod(i - 1, 12)
        ruido, texto = divmod(resto, 3)
        tam, estilo = divmod(fonte, 6)
        familia, italico = divmod(estilo, 2)
        linhas.append((i, fonte, TAMANHOS[tam], FAMILIAS[familia], ESTILOS[italico], texto, RUIDOS[ruido]))
    colunas = ["id", "fonte", "tamanho", "familia", "estilo", "texto", "ruido"]
    return pd.DataFrame(linhas, columns=colunas).set_index("id")


def carregar_folds():
    """Os 5 folds de desenvolvimento. Os ids de teste só são lidos no notebook 04."""
    return json.loads(SPLIT.read_text())["folds"]


def ruido_gaussiano(y, sigma, rng):
    """Ruído gaussiano aditivo, cortado em [0, 1] como num pixel de 8 bits."""
    return np.clip(y + rng.normal(0, sigma, y.shape), 0, 1).astype(np.float32)


def sal_pimenta(y, densidade, rng):
    """Uma fração `densidade` dos pixels vira 0 ou 1, metade de cada."""
    u = rng.random(y.shape)
    return np.where(u < densidade / 2, 0, np.where(u < densidade, 1, y)).astype(np.float32)
