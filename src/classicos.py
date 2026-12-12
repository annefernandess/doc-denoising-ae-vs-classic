"""Filtros clássicos. Entrada e saída: imagem float32 em [0, 1]; bordas por reflexão."""
from functools import partial

import cv2
import numpy as np
from skimage.filters import threshold_otsu, threshold_sauvola

BORDA = cv2.BORDER_REFLECT


def media(x, k):
    return cv2.blur(x, (k, k), borderType=BORDA)


def gaussiano(x, sigma):
    k = 2 * int(np.ceil(3 * sigma)) + 1  # cobre ±3σ; o OpenCV normaliza a máscara para somar 1
    return cv2.GaussianBlur(x, (k, k), sigma, borderType=BORDA)


def mediana(x, k):
    # medianBlur só aceita janelas > 5 em uint8 (a resolução original das imagens) e replica a borda
    r = k // 2
    u = cv2.copyMakeBorder(np.round(x * 255).astype(np.uint8), r, r, r, r, BORDA)
    return cv2.medianBlur(u, k)[r:-r, r:-r].astype(np.float32) / 255


def expansao(x, p_min, p_max):
    a, b = np.percentile(x, [p_min, p_max])
    return np.clip((x - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def otsu(x):
    return (x > threshold_otsu(x)).astype(np.float32)


def sauvola(x, janela, k):
    # r = 0,5: metade da faixa [0, 1], equivalente ao R = 128 do artigo em 8 bits
    return (x > threshold_sauvola(x, window_size=janela, k=k, r=0.5)).astype(np.float32)


def corrigir_fundo(x, janela, estimador="mediana", operacao="divisao"):
    """Estima o papel com uma janela grande e o remove, levando o fundo para o branco (1)."""
    fundo = mediana(x, janela) if estimador == "mediana" else gaussiano(x, janela / 6)
    y = x / np.maximum(fundo, 1 / 255) if operacao == "divisao" else 1 + x - fundo
    return np.clip(y, 0, 1).astype(np.float32)


def catalogo(parametros):
    """Os métodos do notebook 01, com os parâmetros escolhidos lá (resultados/01_melhores.json)."""
    f = {"identidade": lambda x: x, "tudo branco": np.ones_like, "média": media, "gaussiano": gaussiano,
         "mediana": mediana, "expansão de histograma": expansao, "Otsu": otsu, "Sauvola": sauvola,
         "correção de fundo": corrigir_fundo,
         "fundo + expansão": lambda x, janela, p_min, p_max: expansao(corrigir_fundo(x, janela), p_min, p_max),
         "fundo + Otsu": lambda x, janela: otsu(corrigir_fundo(x, janela))}
    return {n: partial(f[n], **p) for n, p in parametros.items()}
