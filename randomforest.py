# RANDOM FOREST

# Importando bibliotecas
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RandomizedSearchCV
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Importando banco de dados
pd.set_option('display.max_columns', None)
df = pd.read_csv("winequality-red.csv", delimiter=',')
print(df.head(10))

print(df.dtypes)

# A variável Quality será mantida como numérica (int), pois, embora represente uma variável ordinal com classes
# de 0 a 10, o RandomForestClassifier já a interpretará como uma variável de classificação multiclasse, não sendo
# necessário convertê-la para o tipo categórico. E as demais variáveis também serão mantidas como float por se tratarem
# de valores decimais

print(df.isnull().sum()) # Não foram encontrados dados faltantes.


print(df.describe()) # Podemos comparar os valores de média e mediana para verificar possíveis outliers usando a função describe,
# A maioria das variáveis parecem não apresentar outliers, exceto a variável 'total sulfur dioxide', para confirmar vou usar outras
# funções.

# Identificar outliers das variáveis preditoras com IQR

X = df.drop('quality', axis=1)
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
outliers = (
    (X < (Q1 - 1.5 * IQR)) |
    (X > (Q3 + 1.5 * IQR))
)
porcentagem_outliers = outliers.mean() * 100
print(porcentagem_outliers)

resumo_outliers = pd.DataFrame({
    'Q1': Q1,
    'Q3': Q3,
    'IQR': IQR,
    'Limite inferior': Q1 - 1.5 * IQR,
    'Limite superior': Q3 + 1.5 * IQR,
    'Nº outliers': outliers.sum(),
    '% outliers': outliers.mean() * 100
})

print(resumo_outliers)

# Verificando as colunas que chamaram atenção 'residual sugar', 'chlorides' (maiores quantidades de outliers) e
# 'free sulfur dioxide', 'total sulfur dioxide', 'citric acid' (valores extremos e negativos)

df.boxplot(column='residual sugar')
plt.show()

df.boxplot(column='chlorides')
plt.show()

df.boxplot(column='free sulfur dioxide')
plt.show()

df.boxplot(column='citric acid')
plt.show()

# Essas variáveis apresentam outliers, mas os valores extremos seguem uma distribuição contínua até o limite superior,
# sem a presença de valores isolados ou discrepantes de forma evidente. Além disso, os valores elevados não são excessivamente
# extremos e não há indícios de que sejam resultado de erros de digitação, por isso não vou removê-los.

df.boxplot(column='total sulfur dioxide')
plt.show()

# A 'total sulfur dioxide' variável apresenta uma distribuição assimétrica e diversos valores extremos identificados pelo critério
# do IQR. Esses valores devem ser investigados quanto à sua plausibilidade antes de qualquer remoção.

print(df.loc[outliers['total sulfur dioxide'], 'total sulfur dioxide'].sort_values())

sns.histplot(df['total sulfur dioxide'], bins=30)
plt.xlabel('Total sulfur dioxide')
plt.ylabel('Frequência')
plt.title('Distribuição de Total Sulfur Dioxide')
plt.show()

# A maior parte dos valores considerados outliers está entre 124 e 165 e apresenta uma distribuição relativamente contínua.
# Em seguida, observa-se um salto para 278 e 289, que são valores mais extremos. No entanto, esses valores parecem representar
# outliers estatísticos, e não necessariamente erros de registro. A presença de uma sequência contínua de valores elevados
# sugere que podem corresponder a observações reais com maior concentração de total sulfur dioxide.

# Verificando o balanceamento da variável target
sns.countplot(x=df['quality'])
plt.xlabel('Quality')
plt.ylabel('Frequência')
plt.title('Distribuição das classes da variável target')
plt.show()

print(df['quality'].value_counts(normalize=True).sort_index() * 100)

# A variável target apresenta uma distribuição assimétrica, com forte concentração dos valores 5 e 6, que juntos
# representam aproximadamente 82,5% das observações. Os valores extremos da escala, especialmente 3 e 8, apresentam baixa
# frequência, representando menos de 2% das observações cada. Assim, o Random Forest pode ter mais dificuldade em fazer boas
# previsões nos valores raros. Primeiro eu vou testar o Random forest sem o balanceamento e avaliar as métricas.

# Correlação
correlation_matrix = df.select_dtypes(include=['number']).corr()
plt.figure(figsize=(10,8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", annot_kws={"size": 10})
plt.title('Matriz de Correlação')
plt.show()

# As correlações mais fortes com a variável 'quality' são: 'alcohol' (0.48); 'sulphates' (0.25); 'density' (-0.17);
# 'total sulfur dioxide' (-0.19); 'citric acid' (0.23) e 'volatile acidity' (-0,39)

# Criando novo dataframe
base = df[['alcohol', 'sulphates', 'density', 'total sulfur dioxide', 'citric acid', 'volatile acidity', 'quality']].copy()
print(base.head())


X = base.drop('quality', axis=1)
Y = base['quality']

print(X.head())
print(Y.head())

# TREINO/TESTE
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=42)

print(X_train.shape)
print(X_test.shape)
print(Y_train.shape)
print(Y_test.shape)


rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, Y_train)
Y_pred = rf_model.predict(X_test)


accuracy = accuracy_score(Y_test, Y_pred)
report = classification_report(Y_test, Y_pred)
conf_matrix = confusion_matrix(Y_test, Y_pred)

# O modelo apresentou desempenho moderado para as classes majoritárias (5, 6 e, em menor grau, 7), mas não foi capaz de
# de identificar as classes minoritárias (3, 4 e 8). O forte desbalanceamento entre as classes provavelmente contribuiu
# para esse comportamento. Além disso, a elevada confusão entre as classes 5 e 6 sugere que essas categorias apresentam
# características semelhantes nas variáveis preditoras.

# Testando uma versão com balanceamento
# Verificando a distribuição original das classes
quality_count = df['quality'].value_counts()
plt.figure(figsize=(8, 6))
quality_count.plot(kind='bar')
plt.show()
print((df['quality'].value_counts(normalize=True)*100))
print(Y_train.value_counts())

# Balanceamento com SMOTE
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_balanced, Y_train_balanced = smote.fit_resample(X_train, Y_train)

# Verificando a distribuição das classes após o balanceamento
print("Distribuição das classes após o balanceamento: ")
print(Y_train_balanced.value_counts())

# Treinando o Random Forest com os dados balanceados
rf_model_balanced = RandomForestClassifier(random_state=42)
rf_model_balanced.fit(X_train_balanced, Y_train_balanced)

# Fazendo previsões no conjunto de teste original
Y_pred_balanced = rf_model_balanced.predict(X_test)

# A aplicação do SMOTE reduziu a acurácia do modelo de 0,67 para 0,62, mas aumentou o F1-macro de 0,33 para 0,36,
# indicando uma pequena melhora no desempenho considerando todas as classes de forma equilibrada. Observou-se também
# melhora na identificação das classes minoritárias, especialmente das classes 4 e 8, que passaram a apresentar valores
# de recall e F1 superiores a zero. Entretanto, o desempenho dessas classes permaneceu baixo. Além disso, a classe 3
# apresentou apenas nove observações reais no conjunto de treinamento, enquanto a classe 8 apresentou 13, de modo que o
# balanceamento dessas classes dependeu fortemente da geração de observações sintéticas. Assim, embora o SMOTE tenha
# reduzido parcialmente os efeitos do desbalanceamento, a baixa representatividade original de algumas classes permanece
# como uma limitação importante do modelo.

# Verificando as métricas no segundo modelo e comparando com o primeiro:
accuracy_smote = accuracy_score(Y_test, Y_pred_balanced)
report_smote = classification_report(Y_test, Y_pred_balanced)
conf_matrix_smote = confusion_matrix(Y_test, Y_pred_balanced)

print(f"Acurácia SMOTE : {accuracy_smote:.2f}")
print("Relatório de Classificação SMOTE: \n", report_smote)
print("Matriz de Confusão SMOTE: \n", conf_matrix_smote)

print(f"Acurácia : {accuracy:.2f}")
print("Relatório de Classificação: \n", report)
print("Matriz de Confusão: \n", conf_matrix)

# O modelo original apresentou maior acurácia (0,67) que o modelo com SMOTE (0,62). Entretanto, o SMOTE
# apresentou maior F1-macro (0,36 contra 0,33), indicando uma pequena melhora no equilíbrio do desempenho
# entre as classes. O modelo original apresentou melhor desempenho principalmente nas classes 5 e 6, que são
# as mais representadas. Com o SMOTE, houve melhora na identificação das classes minoritárias 4 e 8, embora
# o desempenho geral dessas classes ainda tenha sido baixo.

# O modelo apresentou maior dificuldade nas classes 3, 4 e 8, provavelmente devido ao forte desbalanceamento
# dos dados. Enquanto as classes 5 e 6 possuíam centenas de observações no treinamento, as classes 3 e 8
# tinham apenas 9 e 13 observações, respectivamente. O SMOTE reduziu parcialmente esse problema, mas a baixa
# quantidade de dados reais dessas classes ainda limita a capacidade de generalização do modelo.


# Definindo grid de parâmetros:
param_grid = {
     'n_estimators': [50, 100, 200],
     'max_depth': [None, 10, 20, 30],
     'min_samples_split': [2, 5, 10],
     'min_samples_leaf': [1, 2, 4],
     'max_features': ['sqrt', 'log2', None]
}

# Configurando o Randomized Search do primeiro modelo
random_search = RandomizedSearchCV(estimator=rf_model, param_distributions=param_grid,
                                  n_iter=100, cv=5, n_jobs=-1, verbose=2, random_state=42, scoring='accuracy')

# Executando o Randomized Search
random_search.fit(X_train, Y_train)

# Obtendo os melhores parâmetros
best_params = random_search.best_params_
print(f"Melhores Hiperparâmetros: {best_params}")

# Treinando o modelo com os melhores hiperparâmetros encontrados
best_rf_model = random_search.best_estimator_
best_rf_model.fit(X_train, Y_train)

Y_pred_ = best_rf_model.predict(X_test)
accuracy_ = accuracy_score(Y_test, Y_pred_)
report_ = classification_report(Y_test, Y_pred_)
conf_matrix_ = confusion_matrix(Y_test, Y_pred_)

print(f"Acurácia: {accuracy_:.2f}")
print("Relatório de Classificação:\n", report_)
print("Matriz de Confusão:\n", conf_matrix_)

# O ajuste dos hiperparâmetros não melhorou o desempenho geral do modelo. A acurácia caiu ligeiramente de 0,67 para
# 0,66 e o F1 passou de 0,33 para 0,32. Embora tenha ocorrido uma pequena melhora na classe 5 (F1 de 0,74 para 0,75),
# houve redução no desempenho das classes 6 e 7. O modelo continuou sem conseguir classificar as classes 3, 4 e 8,
# mantendo F1-score igual a zero para essas categorias. A matriz de confusão também mostra que as previsões continuam
# concentradas principalmente nas classes 5 e 6. O ajuste de hiperparâmetros não trouxe ganho relevante.

# Fazendo o mesmo com o modelo balanceado com SMOTE
# Utilizando o mesmo grid de parâmetros para o modelo com SMOTE
param_grid_smote = param_grid

# Configurando o Randomized Search para o modelo com SMOTE
random_search_smote = RandomizedSearchCV(
    estimator=rf_model_balanced,
    param_distributions=param_grid_smote,
    n_iter=100,
    cv=5,
    n_jobs=-1,
    verbose=2,
    random_state=42,
    scoring='accuracy'
)

# Executando o Randomized Search com os dados balanceados
random_search_smote.fit(X_train_balanced, Y_train_balanced)

# Obtendo os melhores parâmetros
best_params_smote = random_search_smote.best_params_
print(f"Melhores Hiperparâmetros - SMOTE: {best_params_smote}")

# Obtendo o melhor modelo
best_rf_model_smote = random_search_smote.best_estimator_

# Fazendo previsões no conjunto de teste ORIGINAL
Y_pred_smote = best_rf_model_smote.predict(X_test)

# Avaliando o modelo
accuracy_smote = accuracy_score(Y_test, Y_pred_smote)
report_smote = classification_report(Y_test, Y_pred_smote)
conf_matrix_smote = confusion_matrix(Y_test, Y_pred_smote)

print(f"Acurácia SMOTE: {accuracy_smote:.2f}")
print("Relatório de Classificação SMOTE:\n", report_smote)
print("Matriz de Confusão SMOTE:\n", conf_matrix_smote)

# O modelo Random Forest com SMOTE apresentou acurácia de 0,62 e F1-macro de 0,33, indicando desempenho moderado e
# relativamente baixo quando todas as classes são consideradas com o mesmo peso. O modelo apresentou melhor desempenho
# nas classes majoritárias, especialmente nas classes 5 e 6, com F1-scores de 0,72 e 0,64, respectivamente. A classe 7
# apresentou F1-score de 0,58, enquanto as classes minoritárias 3, 4 e 8 apresentaram baixo desempenho, com F1-scores
# de 0,00, 0,05 e 0,00, respectivamente. Esses resultados indicam que, apesar do balanceamento e ajuste de hiperparâmetros,
# o modelo ainda apresenta dificuldade em identificar corretamente as classes com menor representatividade.

# Os dois modelos, com e sem balanceamento, apresentaram desempenho semelhante, sem diferenças expressivas nas principais
# métricas de avaliação. Dessa forma, a escolha do modelo mais adequado deve considerar o objetivo da análise e a finalidade
# da previsão para a marca. Caso seja mais importante identificar corretamente vinhos de maior ou menor qualidade,
# pode ser mais adequado priorizar o modelo que apresente melhor desempenho especificamente nessas classes. Por outro lado,
# se o objetivo for obter uma classificação mais equilibrada entre todas as categorias de qualidade, o modelo com
# balanceamento pode ser mais apropriado, por considerar de forma mais uniforme as diferentes classes.

# Seria interessante testar outros métodos de balanceamento, para verificar se diferentes estratégias apresentam
# resultados superiores ao SMOTE. Também poderiam ser avaliados outros algoritmos de classificação, bem como diferentes
# variáveis ou combinações de variáveis, buscando identificar quais características melhor contribuem para a previsão da
# qualidade dos vinhos. Outra alternativa seria testar um modelo de regressão, tratando a variável quality como
# numérica, já que suas categorias possuem uma ordem natural de qualidade.