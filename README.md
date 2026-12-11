# Restauração de documentos escaneados: autoencoders convolucionais vs. filtros clássicos

Projeto final da disciplina Aprendizado Profundo (UFPB, 2026.2).

## Pergunta

Quando o deep learning compensa em relação a um filtro clássico de processamento de imagens na restauração de documentos escaneados, e até onde ele generaliza para ruídos que não viu no treino?

1. **Clássico vs. deep learning** nos documentos reais.
2. **Arquiteturas de autoencoder:** denso, convolucional e convolucional com skip connections.
3. **Generalização** para tipos e intensidades de ruído não vistos.

## Dados

Competição [Denoising Dirty Documents](https://www.kaggle.com/c/denoising-dirty-documents) (Kaggle): 144 pares de imagens sujas e limpas em tons de cinza, mais 72 imagens sujas, cujas versões limpas estão no corpus original, o [NoisyOffice](https://archive.ics.uci.edu/dataset/318/noisyoffice) (UCI). As imagens não são versionadas; para baixá-las em `data/`:

```bash
pip install -r requirements.txt
python src/baixar_dados.py
```

## Notebooks

| Notebook                 | Conteúdo                                           |
| ------------------------ | -------------------------------------------------- |
| `00_eda_e_divisao`       | Análise dos dados e divisão em teste e folds       |
| `01_baselines_classicos` | Filtros clássicos                                  |
| `02_autoencoders`        | Busca de hiperparâmetros e treino dos autoencoders |
| `03_generalizacao`       | Ruídos não vistos no treino                        |
| `04_comparacao_final`    | Comparação final; único uso dos conjuntos de teste |
| `05_ocr_bonus`           | Impacto no OCR (opcional)                          |
