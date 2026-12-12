# Restauração de documentos escaneados: autoencoders convolucionais vs. filtros clássicos

Projeto final da disciplina Aprendizado Profundo (UFPB, 2026.2).

## Pergunta

Quando o deep learning compensa em relação a um filtro clássico de processamento de imagens na restauração de documentos escaneados, e até onde ele generaliza para ruídos que não viu no treino?

1. **Clássico vs. deep learning** nos documentos reais.
2. **Arquiteturas de autoencoder:** denso, convolucional e convolucional com skip connections.
3. **Generalização** para tipos e intensidades de ruído não vistos.
4. **Impacto no OCR (bônus):** a restauração melhora a leitura automática do texto?

## Resultados

RMSE médio por documento (imagem inteira, escala [0, 1]; menor é melhor). O teste interno tem 32 documentos de fontes nunca vistas; o externo, 72 documentos com texto novo e duas sujeiras novas (café e pegada).

| Método | Teste interno | Teste externo |
| ------ | ------------- | ------------- |
| Não fazer nada | 0,156 | 0,191 |
| Melhor filtro clássico (correção de fundo + expansão) | 0,033 | 0,038 |
| Autoencoder denso | 0,199 | 0,196 |
| Autoencoder convolucional | 0,021 | 0,024 |
| **Autoencoder convolucional com skips** | **0,013** | **0,017** |

1. **Clássico vs. deep learning:** o autoencoder com skips erra 56–60% menos que o melhor filtro clássico. Ele vence em todos os 104 documentos de teste (Wilcoxon, p < 10⁻⁹). Em troca, é cerca de 30 vezes mais lento na CPU e exige pares de treino sujo/limpo.
2. **Arquiteturas:** a conectividade local é indispensável: a rede densa é pior que não fazer nada. Os skips vencem a rede convolucional sem skips em todos os documentos.
3. **Generalização:** a rede vai bem em fontes, textos e manchas novas do mesmo tipo do treino. Ela perde para a mediana quando o ruído é de outro tipo (sal e pimenta) ou três vezes mais forte que o do treino. Treinada com ruído gaussiano em vez do real, perde até para o filtro clássico nos documentos reais.
4. **OCR (bônus):** o erro de caracteres do Tesseract cai de 5,7% / 15,7% (interno / externo) na imagem suja para 0,66% / 2,37% com o filtro e 0,27% / 0,95% com a rede.

## Como rodar

1. **Ambiente** (Python 3.12):

   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

   O notebook `05` precisa também do Tesseract, instalado no sistema:

   - **macOS:** `brew install tesseract`
   - **Linux (Debian/Ubuntu):** `sudo apt install tesseract-ocr`
   - **Windows:** instalador do [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki); depois, adicione a pasta de instalação (por padrão `C:\Program Files\Tesseract-OCR`) ao `PATH`.

   No Windows, o ambiente é ativado com `.venv\Scripts\activate`.

2. **Dados** (ficam em `data/`, fora do git):

   ```bash
   python src/baixar_dados.py      # Kaggle Denoising Dirty Documents (cópia no Hugging Face)
   python src/teste_externo.py     # gabarito do teste externo: corpus NoisyOffice da UCI, cerca de 450 MB
   ```

3. **Pesos do autoencoder denso** (36 MB cada, fora do git). Os notebooks `02` e `04` precisam deles. O comando abaixo recria só o que falta, em cerca de 30 min:

   ```bash
   python src/busca_redes.py
   ```

4. **Notebooks**, em ordem, de `notebooks/`: `00` → `01` → `02` → `03` → `04` → `05`. Os resultados dos treinos estão versionados em `resultados/`, então cada notebook roda do início ao fim (Restart & Run All) em poucos minutos.

5. **Refazer os treinos do zero** (opcional): apague os arquivos correspondentes em `resultados/` e rode `python src/busca_redes.py` (busca do notebook `02`, cerca de 9 h no Apple M4) e `python src/generalizacao.py` (notebook `03`, cerca de 2,3 h).

## Como o repositório funciona

| Notebook | Conteúdo |
| -------- | -------- |
| `00_eda_e_divisao` | Análise dos dados; divisão por fonte em teste interno e 5 folds |
| `01_baselines_classicos` | 11 filtros clássicos, com parâmetros escolhidos nos folds |
| `02_autoencoders` | Busca de hiperparâmetros e treino dos três autoencoders |
| `03_generalizacao` | Ruídos sintéticos não vistos no treino |
| `04_comparacao_final` | Comparação final; **único** notebook que usa os testes |
| `05_ocr_bonus` | Impacto no OCR |

- **`src/`:** o código reutilizado pelos notebooks.
  - leitura dos dados e ruído sintético: `dados.py`;
  - métricas (RMSE, PSNR, SSIM, CER): `metricas.py`;
  - filtros clássicos: `classicos.py`;
  - arquiteturas: `modelos.py`;
  - laço de treino: `treino.py`;
  - validação cruzada: `validacao.py`;
  - scripts de treino: `busca_redes.py` e `generalizacao.py`;
  - download dos dados: `baixar_dados.py` e `teste_externo.py`.
- **`splits/split.json`:** os ids do teste interno e dos 5 folds, os mesmos para todos os métodos.
- **`resultados/`:** tudo o que os notebooks geram: figuras, tabelas em CSV e JSON e pesos das redes em `modelos/`. Os treinos guardam os resultados ali, e os notebooks só os leem.
- **`DECISOES.md`:** o registro de cada decisão do projeto, com o tipo de justificativa (teoria, dados, validação cruzada ou restrição) e a fonte.

## Dados

Competição [Denoising Dirty Documents](https://www.kaggle.com/c/denoising-dirty-documents) (Kaggle): 144 pares de imagens sujas e limpas em tons de cinza, mais 72 imagens sujas sem gabarito. As versões limpas dessas 72 imagens vêm do corpus original, o [NoisyOffice](https://archive.ics.uci.edu/dataset/318/noisyoffice) (UCI).
