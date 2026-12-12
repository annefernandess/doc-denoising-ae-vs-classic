"""Teste externo: as 72 imagens de test/ do Kaggle, com as versões limpas do NoisyOffice (UCI, partição TE).

`python src/teste_externo.py` baixa o corpus (cerca de 450 MB) e grava data/test_cleaned/.
Só os notebooks 04 e 05 leem essas imagens.
"""
import hashlib
import zipfile
from io import BytesIO
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from PIL import Image

from dados import DATA, listar_ids

URL = "https://archive.ics.uci.edu/static/public/318/noisyoffice.zip"
ZIP = DATA / "noisyoffice.zip"
PASTA = "NoisyOffice/SimulatedNoisyOffice/"
RUIDO = {"c": "café", "f": "dobra", "p": "pegada", "w": "amassado"}


def _pixels(dados):
    return np.asarray(Image.open(BytesIO(dados)).convert("L"))


def montar():
    """Acha cada imagem de test/ no corpus (pixels idênticos) e grava a versão limpa da mesma fonte.

    Devolve, por id, o arquivo do corpus, a fonte e o tipo de sujeira.
    """
    if not ZIP.exists():
        urlretrieve(URL, ZIP)
    z = zipfile.ZipFile(ZIP)
    sujas = {hashlib.md5(_pixels(z.read(n)).tobytes()).hexdigest(): n.rsplit("/", 1)[1]
             for n in z.namelist() if n.startswith(PASTA + "simulated_noisy_images_grayscale/") and n.endswith("_TE.png")}
    destino = DATA / "test_cleaned"
    destino.mkdir(exist_ok=True)
    linhas = []
    for i in listar_ids("test"):
        nome = sujas[hashlib.md5((_pixels((DATA / "test" / f"{i}.png").read_bytes())).tobytes()).hexdigest()]
        fonte, ruido, _ = nome.split("_")  # ex.: FontLre_Noisec_TE.png
        limpa = z.read(f"{PASTA}clean_images_grayscale/{fonte}_Clean_TE.png")
        (destino / f"{i}.png").write_bytes(limpa)
        linhas.append({"id": i, "arquivo": nome, "fonte": fonte, "ruido": RUIDO[ruido[-1]]})
    return pd.DataFrame(linhas).set_index("id")


if __name__ == "__main__":
    t = montar()
    print(len(t), "pares;", t.ruido.value_counts().to_dict())
