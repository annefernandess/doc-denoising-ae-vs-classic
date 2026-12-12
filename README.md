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

## Resultados até aqui

RMSE médio nos 5 folds de validação (imagem inteira, escala [0, 1]):

| Método                                          | RMSE   |
| ----------------------------------------------- | ------ |
| Não fazer nada                                  | 0,155  |
| Melhor filtro clássico (correção de fundo + expansão) | 0,033  |
| Autoencoder denso                               | 0,204  |
| Autoencoder convolucional                       | 0,018  |
| Autoencoder convolucional com skips             | 0,014  |

Os treinos do notebook `02` levam cerca de 9 h e ficam em `resultados/`; o notebook só os lê. Os pesos do autoencoder denso (36 MB cada) não são versionados: `python src/busca_redes.py` os recria em cerca de 30 min.

Generalização (notebook `03`, a mesma rede treinada com ruído gaussiano sintético): na intensidade de treino ela vence o melhor filtro por 8,8 dB de PSNR, mas com 3× essa intensidade ou com ruído sal e pimenta forte perde para a mediana. Treinar com uma faixa de intensidades resolve a extrapolação de intensidade, não a de tipo. Nos documentos reais, a rede treinada com ruído sintético erra 5× mais que a treinada com o ruído real. Os 10 treinos levam cerca de 2,3 h (`python src/generalizacao.py`).

Comparação final (notebook `04`, o único que usa o teste), RMSE médio por documento:

| Método | Teste interno (32 docs) | Teste externo (72 docs) |
| ------ | ----------------------- | ----------------------- |
| Não fazer nada | 0,156 | 0,191 |
| Melhor filtro clássico | 0,033 | 0,038 |
| Autoencoder denso | 0,199 | 0,196 |
| Autoencoder convolucional | 0,021 | 0,024 |
| Autoencoder com skips | 0,013 | 0,017 |

O autoencoder com skips vence o filtro em todos os 104 documentos de teste (Wilcoxon, p < 10⁻⁹). O teste externo usa as versões limpas do NoisyOffice (UCI): `python src/teste_externo.py` baixa o corpus (cerca de 450 MB) e monta os pares em `data/test_cleaned/`.
