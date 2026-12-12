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
| 11 | Janelas dos filtros | Suavização a partir de 3 e bem menor que 16 px; fundo acima de 28 px (revista pela decisão 19) | dados | Letras de 16 a 28 px, traço de 2 px | 00, 9 |
| 12 | Rotação na augmentation | Não usar | dados | Páginas alinhadas na horizontal | 00, 9 |
| 13 | Tamanho do patch | Candidatos 64 e 128 (a decidir por CV) | dados + CV | 64 tem 1,7 a 2,8 linhas; 128 tem 3,5 a 5,6 | 00, 9.1 |
| 14 | Teste externo | As 72 imagens de `test/`, com as versões limpas do NoisyOffice; só no notebook 04, com resultados separados | dados | O teste interno repete as sujeiras do treino; o externo tem texto novo e, em medição preliminar, café e pegada novos | 00, 3 |
| 15 | Seleção de parâmetros dos filtros | Menor RMSE médio nos 5 folds; empates pela regra de um erro-padrão não mudam a escolha (mesmo número de parâmetros) | CV | Stone (1974); Breiman et al. (1984) | 01, 0 |
| 16 | Tratamento de borda | Reflexão | dados | Zeros dão erro quase 4 vezes maior na borda (0,317 contra 0,087) | 01, 2 |
| 17 | Suavização (média, gaussiano, mediana) | Descartada como candidata | CV | As três pioram a imagem suja (RMSE 0,155 a 0,206, contra 0,155) | 01, 3 |
| 18 | Binarização (Otsu, Sauvola) | Descartada como candidata | dados | Mesmo a binarização perfeita tem RMSE 0,119 | 01, 5 |
| 19 | Correção de fundo | Mediana de 21 px, com divisão | CV | RMSE 0,050; a mediana ignora a tinta enquanto ela for minoria na janela | 01, 6 |
| 20 | Combinação de filtros | Correção de fundo (15 px) + expansão (percentis 3 e 25) | dados + CV | Sobra papel irregular e tinta clareada após a correção; RMSE cai de 0,050 para 0,033 | 01, 6.1 |
| 21 | Representante clássico na comparação final | Correção de fundo + expansão | CV | Melhor em RMSE, PSNR e SSIM | 01, 7 |
| 22 | Função de perda | Entropia cruzada binária, com a Sigmoid embutida (em vez do MSE planejado) | dados + teoria | Sigmoid + MSE colapsou em "tudo branco" (RMSE 0,3091, 100% dos pixels saturados); Golik, Doetsch e Ney (2013); saída linear + MSE ficou 30% pior (0,0311 contra 0,0239) | 02, 1.1 e 4.2 |
| 23 | Ativação, inicialização e otimizador | ReLU, He, Adam | teoria | Nair e Hinton (2010); Glorot, Bordes e Bengio (2011); He et al. (2015); Kingma e Ba (2015) | 02, 1 |
| 24 | Tamanho do lote | 32 patches (8 com patch 128, mesmos pixels por passo) | teoria + restrição | Bengio (2012); não buscado por tempo | 02, 1 |
| 25 | Augmentation | Inversões horizontais e verticais; sem rotação nem brilho | teoria + dados | Simard, Steinkraus e Platt (2003); páginas alinhadas | 02, 1 |
| 26 | Níveis de redução | 2 (campo receptivo de 33 px) | dados + CV | Maior letra 28 px; 3 níveis: RMSE 0,0435 contra 0,0239 | 02, 2 e 4.2 |
| 27 | Convolução transposta | Kernel 4, stride 2 | teoria | Odena, Dumoulin e Olah (2016); papel sai uniforme (desvio 0,0002) | 02, 2 e 7.1 |
| 28 | Camada oculta da rede densa | $h = \sqrt{4096 \cdot g}$ | teoria | Média geométrica: as duas compressões têm o mesmo fator; regra atribuída a Masters (1993) (Gu, Kelly e Xiu, 2020) | 02, 2 |
| 29 | Larguras testadas | {8, 16, 32}; 64 excluída | restrição | 18 s por época com 64 canais, cerca de 6 h por rede | 02, 3 |
| 30 | Busca em etapas | Triagem de 16 combinações (3 folds, 15 épocas); 3 melhores em 5 folds até 60 épocas; depois fatores, taxa de A e C e tamanhos | teoria + restrição | Jamieson e Talwalkar (2016); Bengio (2012); custo total medido de 9,4 h | 02, 3 |
| 31 | Paciência do early stopping | 12 épocas | dados | Em 95% dos treinos, o maior intervalo entre melhoras foi de 11 épocas ou menos | 02, 3.2 |
| 32 | Taxa e weight decay (rede B) | 3e-3, sem weight decay | CV | 0,0241 ± 0,0006; weight decay de 1e-2 colapsa | 02, 4.1 |
| 33 | Tamanho do patch | 64 | CV | Empata com 128 (0,0239 contra 0,0243); regra de um erro-padrão | 02, 4.2 |
| 34 | Taxa de A e C | A: 3e-4; C: 3e-3 | CV | Grade estendida nas bordas; A 0,2223 e C 0,0166 em 3 folds | 02, 4.3 |
| 35 | Tamanho das redes | A: gargalo 256; B e C: 32 canais (borda da grade) | CV + restrição | 0,2216; 0,0206; 0,0149 | 02, 4.4 |
| 36 | Teto de épocas | 60 na busca; 150 na validação longa | restrição | As curvas de 60 épocas ainda desciam | 02, 3 e 5 |
| 37 | Dropout | Não usado | dados | Sem sobreajuste: erro de treino igual ao de validação | 02, 5 |
| 38 | Melhor rede | C (com skips, 32 canais): RMSE 0,0139 ± 0,0016 fora do fold | CV | Vence o filtro clássico (0,0330) em 112 de 112 documentos | 02, 6 |
| 39 | Treino final | Todo o desenvolvimento; épocas A 147, B 112, C 87 (mediana); sementes 42, 43 e 44 | teoria | Mediana das melhores épocas da validação longa | 02, 8 |
| 40 | Pesos da rede densa | Fora do git (36 MB cada); `src/busca_redes.py` os recria | restrição | 285 MB no total | — |
| 41 | Dados do eixo 3 | 28 páginas limpas distintas do desenvolvimento + ruído gerado a cada lote | dados | As 112 limpas são 28 páginas repetidas nas 4 sujeiras | 03, 1 |
| 42 | Onde avaliar a generalização | Fora do fold, nos 5 folds de desenvolvimento; o teste só no 04, com as mesmas redes | restrição | O teste só pode ser lido no notebook 04 | 03, 1 |
| 43 | Rede do eixo 3 | Configuração da rede C do notebook 02, sem nova busca | teoria | A pergunta é sobre os dados de treino, não a arquitetura | 03, 1 |
| 44 | σ de treino | 0,1 | dados | Desvio do resíduo real: 0,0948 | 03, 1 |
| 45 | σ de teste | 0,05; 0,1; 0,2; 0,3 (0,5× a 3×) | especificação | Interpolação e extrapolação | 03, 1 |
| 46 | Rede de controle | σ uniforme em [0; 0,2] por lote | teoria | Treino com faixa de σ: Zhang et al. (2017), DnCNN-B; média da faixa = σ de treino | 03, 1 |
| 47 | Densidades de sal e pimenta | 1,2% e 10,0% | dados | Mesmo MSE de entrada que o gaussiano de σ 0,1 e 0,3 | 03, 1 |
| 48 | Parâmetro dos filtros no eixo 3 | O melhor em cada condição (média nos 5 folds) | teoria | Favorece o filtro; conclusão a favor da rede fica conservadora | 03, 3 |
| 49 | Épocas no eixo 3 | Teto 150, paciência 12 | restrição | Os mesmos da validação longa do 02; 2 de 5 folds da rede fixa pararam no teto; dobrar levaria ~5 h | 03, 2 |
| 50 | Comparação pareada no eixo 3 | Wilcoxon por página (28 páginas) | teoria | Wilcoxon (1945); Demšar (2006) | 03, 5 |
| 51 | Pares do teste externo | Imagem de `test/` achada no NoisyOffice (partição TE) por pixels idênticos; limpa da mesma fonte | dados | 72 pares do mesmo tamanho; correlação suja × limpa de 0,72 a 0,99 | 04, 1 |
| 52 | Sujeiras novas no teste externo | Café e pegada novas; amassado repetido; dobra parecida | dados | Correlação máxima do resíduo com o treino: 0,23; 0,29; 0,87; 0,66 (referência 0,89) | 04, 1 |
| 53 | Redes no teste | Treino final com 3 sementes; por documento, a média das sementes | teoria | Mede a variação da inicialização sem escolher semente pelo teste | 04, 3 |
| 54 | Comparação estatística | Wilcoxon pareado: C × melhor filtro e C × B, nos dois testes | teoria | Wilcoxon (1945); Demšar (2006); empate se a diferença < desvio entre sementes | 04, 5 |
| 55 | Eixo 3 no teste | As 5 redes de cada tipo do 03; métrica = média das 5; filtros com os parâmetros do 03 | restrição | Nenhuma rede viu o teste; sem novo treino | 04, 6 |
| 56 | OCR | Tesseract 5.5.5, configuração padrão (inglês) | restrição | Ajustar o OCR exigiria critério medido no teste | 05, 1 |
| 57 | Gabarito de texto | OCR da imagem limpa; 3 páginas (1 por texto, sorteadas) transcritas à mão para medir o piso | dados | CER do OCR da limpa: 0,27%, 1,25% e 0,68% | 05, 2 |
| 58 | Métrica do OCR | CER com espaços normalizados; C = média das 3 sementes | teoria | Levenshtein (1966) | 05, 3 |
