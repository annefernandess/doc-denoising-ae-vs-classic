"""Métricas por imagem, na escala [0, 1]. `python src/metricas.py` roda o autoteste."""
from time import perf_counter

import numpy as np
from skimage.metrics import structural_similarity


def rmse(saida, alvo):
    return float(np.sqrt(np.mean((np.asarray(saida, np.float64) - alvo) ** 2)))


def psnr(saida, alvo):
    e = rmse(saida, alvo)
    return float("inf") if e == 0 else float(20 * np.log10(1 / e))


def ssim(saida, alvo):
    return float(structural_similarity(np.asarray(saida, np.float64), np.asarray(alvo, np.float64), data_range=1))


def tempo_ms(metodo, imagens):
    """Tempo mediano por imagem, em ms, com uma passada de aquecimento descartada."""
    metodo(imagens[0])
    tempos = []
    for x in imagens:
        t = perf_counter()
        metodo(x)
        tempos.append(perf_counter() - t)
    return float(np.median(tempos) * 1000)


def normalizar(texto):
    """Espaços e quebras de linha viram um espaço só: a CER mede caracteres, não a diagramação."""
    return " ".join(texto.split())


def cer(saida, gabarito):
    """Taxa de erro de caracteres: distância de edição de Levenshtein / nº de caracteres do gabarito."""
    a, b = normalizar(saida), normalizar(gabarito)
    linha = list(range(len(a) + 1))
    for j, cb in enumerate(b, 1):
        anterior, linha[0] = linha[0], j
        for i, ca in enumerate(a, 1):
            anterior, linha[i] = linha[i], min(linha[i] + 1, linha[i - 1] + 1, anterior + (ca != cb))
    return linha[-1] / max(len(b), 1)


if __name__ == "__main__":
    img = np.random.default_rng(42).random((64, 64))
    assert rmse(img, img) == 0 and ssim(img, img) == 1 and psnr(img, img) == float("inf")
    assert np.isclose(rmse(np.zeros((8, 8)), np.full((8, 8), 0.1)), 0.1)
    assert np.isclose(psnr(np.zeros((8, 8)), np.full((8, 8), 0.1)), 20)
    assert cer("abc", "abc") == 0 and cer("kitten", "sitting") == 3 / 7 and cer("a  b\nc", "a b c") == 0
    print("ok")
