# random-forest-wine-quality
Random Forest - Classificação da Qualidade de Vinhos

Sobre o projeto

Este projeto foi desenvolvido como uma atividade do curso de Ciência de Dados, com o objetivo de aplicar o algoritmo Random Forest para classificação da qualidade de vinhos.

A variável quality foi utilizada como variável target, enquanto as demais variáveis foram utilizadas como características preditoras.

O projeto também aborda etapas de pré-processamento, análise de outliers, verificação do balanceamento das classes, análise de correlação, treinamento e avaliação do modelo, aplicação do SMOTE e ajuste de hiperparâmetros utilizando Randomized Search.

Base de dados

Foi utilizado o dataset winequality-red.csv, contendo informações físico-químicas de vinhos tintos e sua respectiva classificação de qualidade.

A variável quality possui valores de 3 a 8 e foi utilizada como variável target para o modelo de classificação.

Etapas realizadas
1. Pré-processamento

Inicialmente foram verificadas:

tipos de dados;
presença de dados faltantes;
distribuição das variáveis;
possíveis outliers;
balanceamento da variável target;
correlação entre as variáveis.

Não foram encontrados dados faltantes na base.

2. Análise de outliers

Os outliers das variáveis preditoras foram identificados utilizando o método do IQR (Intervalo Interquartil).

Algumas variáveis apresentaram uma quantidade maior de valores considerados outliers, como residual sugar e chlorides.

Também foram analisadas visualmente algumas variáveis por meio de boxplots e histogramas.

Os valores identificados como outliers não foram removidos, pois apresentavam uma distribuição contínua e não havia indícios de que fossem resultado de erros de registro.

3. Balanceamento da variável target

A variável quality apresentou uma distribuição assimétrica, com forte concentração nas classes 5 e 6.

Essas duas classes representam aproximadamente 82,5% das observações, enquanto as classes 3 e 8 apresentam baixa frequência.

Inicialmente foi treinado um modelo sem realizar balanceamento. Posteriormente, foi utilizado o SMOTE para verificar se o balanceamento das classes poderia melhorar o desempenho do modelo.

4. Seleção das variáveis

Foi construída uma matriz de correlação para verificar quais variáveis apresentavam maior relação com quality.

As variáveis selecionadas foram:

alcohol
sulphates
density
total sulfur dioxide
citric acid
volatile acidity

A partir dessas variáveis foi criada uma nova base para o treinamento do modelo.

5. Treinamento do Random Forest

Os dados foram separados em conjuntos de treinamento e teste utilizando train_test_split, com 75% dos dados para treinamento e 25% para teste.

Foi então treinado um modelo RandomForestClassifier.

O desempenho foi avaliado utilizando:

Acurácia;
Precision;
Recall;
F1-score;
Matriz de confusão.
6. Random Forest com SMOTE

Foi aplicado o SMOTE apenas no conjunto de treinamento para aumentar a representatividade das classes minoritárias.

O modelo com SMOTE apresentou uma redução na acurácia, mas apresentou uma pequena melhora no F1-macro, indicando uma melhora no equilíbrio do desempenho entre as diferentes classes.

Mesmo após o balanceamento, as classes com menor quantidade de observações continuaram apresentando baixo desempenho.

7. Ajuste dos hiperparâmetros

Foi utilizado o RandomizedSearchCV para testar diferentes combinações de hiperparâmetros do Random Forest.

Foram avaliados parâmetros como:

n_estimators
max_depth
min_samples_split
min_samples_leaf
max_features

O ajuste foi realizado tanto para o modelo original quanto para o modelo utilizando SMOTE.

Resultados

O modelo original apresentou acurácia de aproximadamente 0,67 e F1-macro de 0,33.

Após a aplicação do SMOTE, a acurácia caiu para aproximadamente 0,62, mas o F1-macro apresentou uma pequena melhora.

O ajuste dos hiperparâmetros também não trouxe uma melhora relevante no desempenho geral do modelo.

De forma geral, os modelos apresentaram maior dificuldade para classificar as classes minoritárias, principalmente 3, 4 e 8. Esse resultado provavelmente está relacionado à baixa quantidade de observações dessas classes.

Conclusão

Os resultados mostram que o desbalanceamento da variável target teve influência no desempenho do modelo, principalmente na identificação das classes com menor quantidade de observações.

O SMOTE conseguiu reduzir parcialmente esse problema, mas não foi suficiente para melhorar o desempenho de todas as classes.

Também foi observado que o ajuste dos hiperparâmetros não trouxe uma melhora significativa no modelo.

Como possibilidades para trabalhos futuros, seria interessante testar outros métodos de balanceamento, outros algoritmos de classificação e diferentes combinações de variáveis.

Também poderia ser avaliada a utilização de um modelo de regressão, considerando que a variável quality possui uma ordem natural entre suas categorias.

Tecnologias utilizadas
Python
Pandas
Matplotlib
Seaborn
Scikit-learn
Imbalanced-learn
Random Forest
SMOTE
Randomized Search
Estrutura do projeto
├── tarefa_randomforest_github.py
├── winequality-red.csv
└── README.md
Objetivo do projeto

Aplicar na prática conceitos de Machine Learning supervisionado, utilizando o Random Forest para classificação e avaliando como o balanceamento das classes e o ajuste de hiperparâmetros influenciam o desempenho do modelo.
