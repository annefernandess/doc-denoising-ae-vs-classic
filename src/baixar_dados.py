"""Baixa o Denoising Dirty Documents (cópia no Hugging Face) para data/."""
from pathlib import Path

import pandas as pd

from dados import DATA

URL = "https://huggingface.co/datasets/joytafty/denoising-dirty-documents-{}/resolve/{}/data/train-00000-of-00001-{}.parquet"
FONTES = {
    "train": ("train", "7502c330be750b55b6a0b7e11bcfb30b55c70db1", "c8b0539680ae212f"),
    "train_cleaned": ("cleaned", "f68cb893ee34e42e6c9c8156d803f3abdc4a6b39", "ca45599f78622a57"),
    "test": ("test", "02f3b3da58943687b4eee8e5b10654d83c4b114c", "6fc173aae73612ee"),
}

for pasta, fonte in FONTES.items():
    destino = DATA / pasta
    destino.mkdir(parents=True, exist_ok=True)
    imagens = pd.read_parquet(URL.format(*fonte))["image"]
    for img in imagens:
        (destino / Path(img["path"]).name).write_bytes(img["bytes"])
    print(f"{pasta}: {len(imagens)} imagens")
