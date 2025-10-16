**Teste de Regressão Linear — Dataset Diabetes (scikit-learn)**
**Alunos: Pedro Chaves (RM553988), Iago Diniz (RM553776), Enzzo Monteiro (RM552616) e Lucas Garcia (RM554070)**
Visão geral

Dados: 442 pacientes, 10 features contínuas (ex.: idade, sexo, IMC/bmi, PA, medidas bioquímicas) e alvo contínuo target (progressão da doença em 1 ano).

**Objetivo: prever target e discutir EDA, regressão linear, seleção de variáveis e comparação OLS × ODR/TLS.**

**O que o notebook faz (em blocos)**

**Carregamento (Bloco 1)**
load_diabetes(as_frame=True) → cria df = features + target.

**EDA (Bloco 2)**
Matriz de correlação e correlação de cada feature com target.
Histogramas de todas as colunas.

Resposta: as features já vêm padronizadas (média ≈ 0, desvio ≈ 1). O alvo não.
Para OLS simples a normalização extra não é obrigatória; é recomendada se usar regularização (Ridge/Lasso) ou modelos sensíveis à escala.

**Modelo completo (Bloco 3)**
Split 80/20 (seed 42).
LinearRegression com todas as 10 features.
Relatório: coeficientes, intercepto e R² de treino/teste.

Resultados (exemplo de preenchimento):

Intercepto: 151.3456

R² treino: 0.5279

R² teste: 0.4526

**Seleção por correlação (Bloco 4)**
Calcula correlação no TREINO e remove 2 features com menor |cor| (evita leakage).
Reajusta LinearRegression apenas com as demais.

Resultados:

Removidas: 'sex', 's2'

Intercepto: 151.3480

R² treino: 0.5080

R² teste: 0.4389

**Comparação objetiva (Bloco 5)**
Tabela com R²_test, RMSE_test, MAE_test dos dois modelos.
Conclusão automática indica o vencedor pelo maior R²_test (e apoio de menor RMSE/MAE).

Resposta curta: O modelo completo teve melhor desempenho no teste.

**Parte B — 1 feature: OLS (Bloco 6)**
Escolhida bmi (tipicamente entre as mais correlacionadas).
Ajuste OLS, R²_test e RMSE_test, gráfico com pontos e resíduos verticais.

Resultados:

m (coef): 998.577689 | b (intercepto): 152.003354

R² teste: 0.2334 | RMSE teste: 63.7325

Parte B — 1 feature: ODR/TLS (Bloco 7)

Implementado via TLS/PCA (SVD): minimiza distâncias ortogonais à reta.

**Discussão (Bloco 8) — Respostas**

Quando OLS e ODR diferem bastante?
Quando há ruído também em X, range pequeno de X, unidades muito diferentes entre X e Y ou outliers oblíquos. O OLS assume X sem erro e minimiza resíduos verticais; ODR/TLS usa a distância ortogonal e pode “girar” a reta.

Por que ODR é melhor com erro em X e Y?
OLS sofre atenuação da inclinação (enviesa para zero) se X tem erro. O ODR/TLS reparte o erro entre X e Y e encontra a direção latente da relação.

Efeito da escala/unidades no ODR (e por que padronizar)?
ODR usa métrica euclidiana; unidades dominantes mudam a solução. Padronizar X e Y (z-score) torna a métrica isotrópica e a solução depende da correlação, não das unidades.

Quem generaliza melhor aqui? Critério.
Compare R²_test (principal) e RMSE_test (apoio). Em geral, com 1 feature no Diabetes, OLS e ODR ficam parecidos; se empatarem, prefira OLS pela simplicidade. Se ODR tiver maior R²_test e menor RMSE, ele generalizou melhor.

**Como reproduzir:**

Executar os blocos na ordem 1→8.
Se sua versão do scikit-learn for antiga, o RMSE é calculado como np.sqrt(mean_squared_error(...)) (sem squared=False).

**Observações rápidas**
Tipicamente bmi e s5 aparecem entre as mais correlacionadas positivamente com o alvo; confirme pelos números do Bloco 2 do seu run.
A seleção por correlação foi feita apenas no treino para evitar viés.