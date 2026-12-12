"""Treino com patches aleatórios, early stopping e validação cruzada com resultados em cache."""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from dados import RESULTADOS
from modelos import criar_modelo, n_parametros, restaurada
from util import SEED, escolher_device, fixar_sementes

DEVICE = escolher_device()
CACHE = RESULTADOS / "02_cv"
PESOS = RESULTADOS / "modelos"


PERDAS = {
    "bce": F.binary_cross_entropy_with_logits,  # Sigmoid + entropia cruzada
    "mse": lambda z, y: F.mse_loss(torch.sigmoid(z), y),  # Sigmoid + MSE
    "mse_linear": F.mse_loss,  # saída linear + MSE
}


class Patches:
    """Imagens no device, com sorteio de patches. Uma época tem tantos patches quantos cabem lado a lado."""

    def __init__(self, pares, patch):
        ids = sorted(pares)
        A = max(pares[i][0].shape[0] for i in ids)
        L = max(pares[i][0].shape[1] for i in ids)
        cheia = np.zeros((2, len(ids), A, L), np.float32)
        for k, i in enumerate(ids):
            for c in range(2):
                a, l = pares[i][c].shape
                cheia[c, k, :a, :l] = pares[i][c]
        self.x, self.y = torch.from_numpy(cheia).to(DEVICE)
        self.patch = patch
        self.formas = np.array([pares[i][0].shape for i in ids])
        por_imagem = (self.formas // patch).prod(axis=1)
        self.ordem = np.repeat(np.arange(len(ids)), por_imagem)

    def epoca(self, lote, rng):
        p = self.patch
        doc = rng.permutation(self.ordem)
        lin = rng.integers(0, self.formas[doc, 0] - p + 1)
        col = rng.integers(0, self.formas[doc, 1] - p + 1)
        passo = np.arange(p)
        # flips: percorrer as linhas ou colunas do patch de trás para a frente
        lin = lin[:, None] + np.where(rng.random(len(doc))[:, None] < 0.5, passo, passo[::-1])
        col = col[:, None] + np.where(rng.random(len(doc))[:, None] < 0.5, passo, passo[::-1])
        doc, lin, col = (torch.from_numpy(v).to(DEVICE) for v in (doc, lin, col))
        for k in range(0, len(doc), lote):
            s = slice(k, k + lote)
            idx = (doc[s, None, None], lin[s, :, None], col[s, None, :])
            yield self.x[idx][:, None], self.y[idx][:, None]


def restaurar(modelo, x, perda):
    """Aplica a rede a uma imagem inteira (numpy -> numpy)."""
    modelo.eval()
    with torch.no_grad():
        t = torch.from_numpy(x)[None, None].to(next(modelo.parameters()).device)
        return restaurada(modelo(t), perda)[0, 0].cpu().numpy()


def preparar_validacao(pares):
    """Agrupa as imagens por tamanho, para avaliar em lote."""
    grupos = {}
    for i in sorted(pares):
        grupos.setdefault(pares[i][0].shape, []).append(i)
    return [tuple(torch.from_numpy(np.stack([pares[i][c] for i in ids]))[:, None].to(DEVICE) for c in range(2))
            for ids in grupos.values()]


def rmse_validacao(modelo, grupos, perda, lote=8):
    """RMSE médio por documento, na imagem inteira."""
    modelo.eval()
    erros = []
    with torch.no_grad():
        for x, y in grupos:
            for k in range(0, len(x), lote):
                erros.append(((restaurada(modelo(x[k:k + lote]), perda) - y[k:k + lote]) ** 2).mean(dim=(1, 2, 3)).sqrt())
    return torch.cat(erros).mean().item()


def treinar(cfg, pares_treino, pares_val=None, epocas=200, paciencia=None, seed=SEED):
    """Treina e devolve (modelo, histórico). Com validação, restaura os pesos da melhor época."""
    fixar_sementes(seed)
    rng = np.random.default_rng(seed)
    modelo = criar_modelo(cfg).to(DEVICE)
    otim = torch.optim.Adam(modelo.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    perda = PERDAS[cfg["perda"]]
    dados = Patches(pares_treino, cfg["patch"])
    val = preparar_validacao(pares_val) if pares_val else None
    hist = {"treino": [], "val": []}
    melhor, melhor_epoca, pesos = float("inf"), 0, None
    inicio = time.perf_counter()
    for e in range(1, epocas + 1):
        modelo.train()
        soma = torch.zeros((), device=DEVICE)
        n = 0
        for x, y in dados.epoca(cfg["lote"], rng):
            if "sigma_max" in cfg:  # notebook 03: ruído gaussiano novo a cada lote, σ sorteado na faixa
                s = rng.uniform(cfg["sigma_min"], cfg["sigma_max"])
                x = (y + s * torch.randn_like(y)).clamp(0, 1)
            otim.zero_grad(set_to_none=True)
            saida = modelo(x)
            erro = perda(saida, y)
            erro.backward()
            otim.step()
            soma += F.mse_loss(restaurada(saida.detach(), cfg["perda"]), y) * len(x)
            n += len(x)
        hist["treino"].append((soma / n).sqrt().item())
        if val is None:
            continue
        hist["val"].append(rmse_validacao(modelo, val, cfg["perda"]))
        if hist["val"][-1] < melhor:
            melhor, melhor_epoca = hist["val"][-1], e
            pesos = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        elif paciencia and e - melhor_epoca >= paciencia:
            break
    if pesos is not None:
        modelo.load_state_dict(pesos)
    hist.update(melhor=melhor, melhor_epoca=melhor_epoca, segundos=time.perf_counter() - inicio,
                parametros=n_parametros(modelo), device=DEVICE.type)
    return modelo, hist


def nome_cfg(cfg):
    return "_".join(f"{k}-{v:g}" if isinstance(v, float) else f"{k}-{v}" for k, v in sorted(cfg.items()))


def validar_cfg(cfg, pares, fold, epocas, paciencia, folds=None, treinar_se_faltar=True, guardar_pesos=False):
    """Validação cruzada de uma configuração. Cada fold treinado é guardado e reaproveitado."""
    CACHE.mkdir(parents=True, exist_ok=True)
    PESOS.mkdir(parents=True, exist_ok=True)
    saida = []
    for k in folds or sorted(fold.unique()):
        nome = f"{nome_cfg(cfg)}_ep-{epocas}_pac-{paciencia}_fold-{k}"
        arq = CACHE / f"{nome}.json"
        if not arq.exists() or (guardar_pesos and not (PESOS / f"{nome}.pt").exists()):
            if not treinar_se_faltar:
                raise FileNotFoundError(f"{arq.name}: rode `python src/busca_redes.py`")
            modelo, hist = treinar(cfg, {i: pares[i] for i in pares if fold[i] != k},
                                   {i: pares[i] for i in pares if fold[i] == k}, epocas, paciencia)
            if guardar_pesos:
                torch.save(modelo.state_dict(), PESOS / f"{nome}.pt")
            arq.write_text(json.dumps({"cfg": cfg, "fold": int(k), **hist}))
            print(f"{nome}: {hist['melhor']:.4f} (época {hist['melhor_epoca']}, {hist['segundos']:.0f} s)", flush=True)
            if DEVICE.type == "mps":
                torch.mps.empty_cache()
        saida.append(json.loads(arq.read_text()))
    return saida


def carregar_pesos(cfg, nome):
    modelo = criar_modelo(cfg).to(DEVICE)
    modelo.load_state_dict(torch.load(PESOS / f"{nome}.pt", map_location=DEVICE))
    return modelo.eval()
