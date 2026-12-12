"""Busca de hiperparâmetros e treino final das redes (notebook 02).

`python src/busca_redes.py` treina o que faltar e guarda tudo em resultados/; o notebook só lê.
"""
import json
from itertools import product

import numpy as np
import pandas as pd
import torch

from dados import RESULTADOS
from treino import PESOS, nome_cfg, treinar, validar_cfg
from validacao import carregar_desenvolvimento

EPOCAS, PACIENCIA = 60, 12      # busca: teto por restrição de tempo; paciência medida no piloto
EPOCAS_TRIAGEM = 15             # primeira rodada da etapa 1
EPOCAS_LONGAS = 150             # validação das três redes escolhidas
TRES = (1, 2, 3)                # folds da triagem
SEMENTES = (42, 43, 44)
BASE = {"modelo": "conv", "largura": 16, "niveis": 2, "patch": 64, "lote": 32, "perda": "bce"}
TAXAS, DECAIMENTOS = (3e-4, 1e-3, 3e-3, 1e-2), (0.0, 1e-4, 1e-3, 1e-2)
LARGURAS, GARGALOS = (8, 16, 32), (64, 256, 1024)
TAXAS_A, TAXAS_C = (1e-4, 3e-4, 1e-3, 3e-3), (1e-3, 3e-3, 1e-2)


def denso(cfg, gargalo):
    return {**{k: v for k, v in cfg.items() if k not in ("largura", "niveis")}, "modelo": "denso", "gargalo": gargalo}


class Busca:
    def __init__(self, treinar_se_faltar):
        self.pares, self.fold = carregar_desenvolvimento()
        self.treinar = treinar_se_faltar

    def tabela(self, cfgs, epocas=EPOCAS, paciencia=PACIENCIA, folds=None, pesos=False):
        """Uma linha por configuração: RMSE médio e desvio entre folds, do melhor para o pior."""
        linhas = []
        for c in cfgs:
            r = validar_cfg(c, self.pares, self.fold, epocas, paciencia, folds, self.treinar, pesos)
            v = np.array([h["melhor"] for h in r])
            linhas.append({**c, "media": v.mean(), "desvio": v.std(ddof=1), "ep": v.std(ddof=1) / len(v) ** 0.5,
                           "epoca": int(np.median([h["melhor_epoca"] for h in r])),
                           "parametros": r[0]["parametros"],
                           "s/época": np.mean([h["segundos"] / len(h["val"]) for h in r]), "cfg": c, "hist": r})
        return pd.DataFrame(linhas).sort_values("media", ignore_index=True)

    def etapa1(self):
        """Taxa x weight decay na rede B: triagem curta de 16 combinações, e as 3 melhores até o fim."""
        triagem = self.tabela([{**BASE, "lr": a, "wd": w} for a, w in product(TAXAS, DECAIMENTOS)],
                              EPOCAS_TRIAGEM, None, TRES)
        final = self.tabela(triagem.cfg[:3])
        return triagem, final, mais_simples(final, ["wd"], [False])

    def etapa2a(self, cfg):
        """Fatores estruturais, um por vez, na rede B e em 3 folds."""
        return self.tabela([cfg, {**cfg, "perda": "mse_linear"}, {**cfg, "patch": 128, "lote": 8},
                            {**cfg, "patch": 128, "lote": 8, "niveis": 3}], folds=TRES)

    def taxas_ac(self, cfg):
        """A taxa escolhida na rede B serve para A e C? A grade foi estendida onde o melhor valor ficou na borda."""
        return self.tabela([{**denso(cfg, 256), "lr": a} for a in TAXAS_A] +
                           [{**cfg, "modelo": "skip", "lr": a} for a in TAXAS_C], folds=TRES)

    def etapa2b(self, cfg, taxa):
        """Tamanho de cada arquitetura, cada uma com a sua taxa."""
        return {"A": self.tabela([{**denso(cfg, g), "lr": taxa["A"]} for g in GARGALOS]),
                "B": self.tabela([{**cfg, "largura": l} for l in LARGURAS]),
                "C": self.tabela([{**cfg, "modelo": "skip", "largura": l, "lr": taxa["C"]} for l in LARGURAS])}

    def longa(self, cfgs):
        return {n: self.tabela([c], EPOCAS_LONGAS, PACIENCIA, pesos=True).iloc[0] for n, c in cfgs.items()}

    def finais(self, longas):
        """Treino em todo o desenvolvimento, com 3 sementes, pelo número mediano de épocas da CV."""
        arq = RESULTADOS / "02_finais.json"
        saida = json.loads(arq.read_text()) if arq.exists() else {}
        for n, linha in longas.items():
            for s in SEMENTES:
                nome = f"final_{n}_{s}"
                if nome in saida and saida[nome]["cfg"] == linha.cfg and (PESOS / f"{nome}.pt").exists():
                    continue
                if not self.treinar:
                    raise FileNotFoundError(f"{nome}: rode `python src/busca_redes.py`")
                modelo, hist = treinar(linha.cfg, self.pares, None, int(linha.epoca), seed=s)
                torch.save(modelo.state_dict(), PESOS / f"{nome}.pt")
                saida[nome] = {"cfg": linha.cfg, "epocas": int(linha.epoca), **hist}
                arq.write_text(json.dumps(saida, indent=1))
                print(nome, linha.epoca, f"{hist['segundos']:.0f} s", flush=True)
        return saida


def mais_simples(tabela, colunas, crescente):
    """Regra de um erro-padrão: a mais simples entre as que empatam com a melhor."""
    limite = tabela.media[0] + tabela.ep[0]
    return tabela[tabela.media <= limite].sort_values(colunas + ["media"], ascending=crescente + [True]).cfg.iloc[0]


def escolher(estagios):
    """Aplica as decisões da busca em sequência e devolve tudo o que o notebook mostra."""
    b = estagios
    r = {}
    r["triagem"], r["taxas"], cfg = b.etapa1()
    r["cfg_etapa1"] = cfg
    r["fatores"] = b.etapa2a(cfg)
    r["cfg_etapa2"] = cfg = mais_simples(r["fatores"], ["parametros", "patch"], [True, True])
    r["taxas_ac"] = t = b.taxas_ac(cfg)
    r["taxa"] = {n: t[t.modelo == m].lr.iloc[0] for n, m in (("A", "denso"), ("C", "skip"))}
    r["tamanhos"] = b.etapa2b(cfg, r["taxa"])
    r["escolhidas"] = {n: mais_simples(t, ["parametros"], [True]) for n, t in r["tamanhos"].items()}
    r["longas"] = b.longa(r["escolhidas"])
    r["finais"] = b.finais(r["longas"])
    return r


if __name__ == "__main__":
    r = escolher(Busca(treinar_se_faltar=True))
    for n, l in r["longas"].items():
        print(n, nome_cfg(l.cfg), f"{l.media:.4f} ± {l.desvio:.4f}", "épocas", l.epoca)
