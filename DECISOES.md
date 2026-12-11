# Registro de decisões

| #   | Decisão | Valor | Tipo (teoria / dados / CV / restrição) | Fonte (autor, ano) ou evidência | Notebook, seção |
| --- | ------- | ----- | -------------------------------------- | ------------------------------- | --------------- |
| 1 | Tipo de rede | Totalmente convolucional, treinada em patches | dados + teoria | Dois tamanhos de imagem (420 × 540 e 258 × 540); Long, Shelhamer e Darrell (2015) | 00, 1.2 |
| 2 | Unidade da divisão | Fonte tipográfica (18 grupos de 8 documentos) | dados + teoria | Só 36 páginas limpas e 7 sujeiras, repetidas; Kaufman et al. (2012); Roberts et al. (2017) | 00, 2 e 3 |
| 3 | Tamanho do teste | 4 fontes = 32 documentos (22%) | teoria | K = N/5: Abu-Mostafa, Magdon-Ismail e Lin (2012) | 00, 3 |
| 4 | Número de folds | 5 | teoria + restrição | K = N/5; 10 folds (Kohavi, 1995) deixariam 1 ou 2 fontes por fold e dobrariam os treinos | 00, 3 |
| 5 | Estratificação | Tamanho da letra | dados | Determina também o tamanho da imagem | 00, 3 |
| 6 | Escala das intensidades | [0, 1], dividindo por 255 | dados | Histograma não gaussiano (tinta e papel); alvo compatível com Sigmoid | 00, 5 |
| 7 | Baselines triviais | Identidade (RMSE 0,155) e tudo branco (0,289) | dados | O branco é pior que não fazer nada | 00, 6 |
| 8 | σ do ruído sintético de treino | 0,1 | dados | Ruído real: σ = 0,095 ± 0,021 | 00, 7 |
| 9 | Principal candidato clássico | Correção de fundo; sem combinação com mediana | dados | Ruído de baixa frequência, que só escurece e não é impulsivo | 00, 8 |
| 10 | Campo receptivo mínimo | 28 px | dados | Altura da maior letra | 00, 9 |
| 11 | Janelas dos filtros | Suavização a partir de 3 e bem menor que 16 px; fundo acima de 28 px | dados | Letras de 16 a 28 px, traço de 2 px | 00, 9 |
| 12 | Rotação na augmentation | Não usar | dados | Páginas alinhadas na horizontal | 00, 9 |
| 13 | Tamanho do patch | Candidatos 64 e 128 (a decidir por CV) | dados + CV | 64 tem 1,7 a 2,8 linhas; 128 tem 3,5 a 5,6 | 00, 9.1 |
| 14 | Teste externo | As 72 imagens de `test/`, com as versões limpas do NoisyOffice; só no notebook 04, com resultados separados | dados | O teste interno repete as sujeiras do treino; o externo tem texto novo e, em medição preliminar, café e pegada novos | 00, 3 |
