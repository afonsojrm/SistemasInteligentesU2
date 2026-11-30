# Relatório - Problema 1: Rede Adaline para Classificação de Retornos de Radares Ionosféricos

**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Semestre:** 2026.2  
**Docente:** Pedro Thiago Valério de Souza  
**Dataset:** Ionosphere (UCI Machine Learning Repository) - 351 amostras e 34 atributos contínuos

---

## 1. Descrição do Problema e Pré-processamento

Sistemas de radar de alta frequência (HF) sondam a ionosfera enviando pulsos de rádio e analisando os sinais refletidos. No dataset **Ionosphere**, cada retorno é descrito por 34 valores contínuos obtidos por autocorrelação de pulsos, rotulado como `good` (estrutura eletrônica coerente detectada) ou `bad` (sem estrutura coerente). Do total de **351 amostras**, **225** são `good` ($64.1\%$) e **126** são `bad` ($35.9\%$).

### Etapas de Pré-processamento realizadas:
- **Recodificação bipolar dos rótulos:** `good` foi mapeado para `+1` e `bad` para `-1`.
- **Verificação de valores ausentes e atributos constantes:** Não foram encontrados valores ausentes (`0`). Na checagem de atributos com valor único, a coluna **`f2`** apresentou variância zero em toda a base e foi removida, restando **33 atributos úteis**.
- **Divisão treino/teste estratificada:** Separação de $80\%$ para treino (**280 amostras**) e $20\%$ para teste (**71 amostras**), usando `random_state=42` e mantendo a proporção original entre as classes.
- **Padronização Z-score:** Aplicada com `StandardScaler` ajustado exclusivamente sobre o conjunto de treino para evitar vazamento de dados (*data leakage*), resultando no treino em média máxima `0.000000` e desvio padrão médio `1.0000`.

---

## 2. Análise das Tarefas Solicitadas

### Tarefa 1: Justificativa algébrica da normalização para a Regra Delta

Na Rede Adaline, a ativação linear é usada durante o treino para minimizar a função de erro quadrático médio:

$$J(w) = \frac{1}{2N} \sum_{i=1}^{N} (y_i - w^T x_i)^2$$

O gradiente dessa função leva à atualização da **regra Delta**:

$$\Delta w = \eta \sum_{i=1}^{N} (y_i - \hat{y}_i) x_i$$

A geometria da superfície de erro quadrática depende da matriz Hessiana $H = \frac{1}{N} X^T X$. Quando os atributos de entrada possuem escalas ou variâncias muito diferentes, o número de condicionamento $\kappa = \lambda_{\max} / \lambda_{\min}$ (razão entre o maior e o menor autovalor de $H$) torna-se elevado, formando vales estreitos e alongados. Como a condição de estabilidade da descida do gradiente exige:

$$\eta < \frac{2}{\lambda_{\max}}$$

escalas desproporcionais aumentam $\lambda_{\max}$ e obrigam o uso de uma taxa $\eta$ muito pequena ou provocam oscilações e divergência ao cruzar as paredes estreitas do vale. Com a padronização Z-score ($\mu = 0, \sigma = 1$), todas as variáveis ficam na mesma escala, melhorando o condicionamento de $H$ e permitindo que a descida do gradiente avance de forma estável em direção ao mínimo global.

---

### Tarefa 2: Estudo da taxa de aprendizagem ($\eta$)

A Adaline foi treinada com `SGDClassifier(loss='squared_error', penalty=None, learning_rate='constant')`, fixando **$N = 200$ épocas** sobre as 280 amostras de treino para cinco taxas distintas:

| Taxa ($\eta$) | Perda inicial | Perda final | Comportamento observado |
| :---: | :---: | :---: | :--- |
| `0.0001` | 0.4618 | 0.1907 | Convergiu de forma gradual, mas ainda descendo ao final das 200 épocas |
| **`0.001`** | **0.2960** | **0.1851** | **Convergiu com curva suave e atingiu a menor perda final** |
| `0.01` | 0.2270 | 0.2204 | Convergiu com oscilação visível em torno de um patamar mais alto |
| `0.05` | 9.51e+01 | 3.17e+23 | Divergiu logo nas primeiras épocas |
| `0.1` | 3.04e+23 | 1.13e+24 | Divergiu de forma explosiva |

![Comparação das taxas convergentes](graficos/comparacao_taxas_convergentes.png)

![Convergência eta 0.0001](graficos/convergencia_eta_0.0001.png)

![Convergência eta 0.001](graficos/convergencia_eta_0.001.png)

![Convergência eta 0.01](graficos/convergencia_eta_0.01.png)

![Convergência eta 0.05](graficos/convergencia_eta_0.05.png)

![Convergência eta 0.1](graficos/convergencia_eta_0.1.png)

**Análise:**  
A taxa escolhida foi **$\eta = 0.001$** (`1e-3`), pois apresentou a **menor perda final (`0.1851`)** mantendo a curva de descida limpa e sem oscilações. Com `0.0001`, o passo foi lento e não alcançou o mesmo mínimo em 200 épocas; com `0.01`, o passo já ficou próximo do limite de estabilidade, causando oscilação contínua; e com `0.05` e `0.1`, ultrapassou o limite $\frac{2}{\lambda_{\max}}$, levando à divergência numérica na ordem de `1e+23` a `1e+24`.

---

### Tarefa 3: Avaliação no Conjunto de Teste (20%)

Métricas obtidas sobre as **71 amostras de teste** usando o modelo treinado com $\eta = 0.001$:

- **Acurácia Global no Teste:** **0.9155** ($91.55\%$)

| Classe | Precisão | Recall | F1-Score | Suporte (Qtd Real) |
| :--- | :---: | :---: | :---: | :---: |
| **`bad (-1)`** | 1.0000 | 0.7600 | 0.8636 | 25 |
| **`good (+1)`** | 0.8846 | 1.0000 | 0.9388 | 46 |

![Matriz de confusão Adaline](graficos/matriz_confusao.png)

Matriz de Confusão Numérica:
- **Real: `bad (-1)`** $\rightarrow$ **19** previstos como `bad (-1)`, **6** previstos como `good (+1)`.
- **Real: `good (+1)`** $\rightarrow$ **0** previstos como `bad (-1)`, **46** previstos como `good (+1)`.

---

### Tarefa 4: Erro mais crítico no monitoramento automático

**Qual tipo de erro é mais crítico?**  
No monitoramento da ionosfera, o erro mais crítico é **classificar um retorno `bad (-1)` como `good (+1)`** (falso positivo para `good`), que corresponde exatamente a todos os **6 erros** cometidos pelo modelo no conjunto de teste.

**Justificativa:**  
A classe `bad` indica ausência de estrutura ionosférica coerente, situação ligada a perturbações, interferência ou falha na reflexão dos pulsos de rádio HF. Quando o sistema classifica erroneamente um retorno `bad` como `good`, o operador ou algoritmo de controle assume que a camada está estável para transmissão ou correção de sinais de GPS e deixa de chavear para rotas ou frequências alternativas, causando perda de enlace ou degradação na navegação sem gerar alerta. Já o erro inverso (falso alarme indicando `bad`) apenas levaria a uma troca preventiva de frequência ou revisão operacional.
