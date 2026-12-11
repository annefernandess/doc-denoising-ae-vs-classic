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


if __name__ == "__main__":
    img = np.random.default_rng(42).random((64, 64))
    assert rmse(img, img) == 0 and ssim(img, img) == 1 and psnr(img, img) == float("inf")
    assert np.isclose(rmse(np.zeros((8, 8)), np.full((8, 8), 0.1)), 0.1)
    assert np.isclose(psnr(np.zeros((8, 8)), np.full((8, 8), 0.1)), 20)
    print("ok")
