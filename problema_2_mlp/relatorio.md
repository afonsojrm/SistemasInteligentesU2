# Relatório - Problema 2: Rede MLP para Detecção de Ataques em Redes de Computadores

**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Semestre:** 2026.2  
**Docente:** Pedro Thiago Valério de Souza  
**Dataset:** NSL-KDD (`KDDTrain+.txt`: 125.973 amostras; `KDDTest+.txt`: 22.544 amostras)

---

## 1. Descrição do Problema e Pré-processamento

Sistemas de Detecção de Intrusão (IDS) identificam conexões maliciosas (ataques de negação de serviço DoS, varreduras Probe, acesso remoto R2L e elevação de privilégio U2R) misturadas ao tráfego legítimo de uma rede. Como a separação entre tráfego normal e ataque envolve relações não lineares entre múltiplos atributos de pacote, conexão e tráfego, utiliza-se um Perceptron Multicamadas (**MLP**) implementado em PyTorch.

### Etapas de Pré-processamento realizadas:
1. **Carregamento e descarte:** Foram carregados `KDDTrain+.txt` (`125.973` amostras) e `KDDTest+.txt` (`22.544` amostras) com as 43 colunas especificadas, descartando `difficulty_level`.
2. **Binarização da variável alvo:** O rótulo original (`attack_type`) foi convertido em problema binário: `0` para `normal` e `1` para qualquer tipo de ataque. A proporção de ataques ficou em **$46.54\%$** no `KDDTrain+` e **$56.92\%$** no `KDDTest+`.
3. **One-Hot Encoding:** Aplicado nos 3 atributos categóricos (`protocol_type`, `service`, `flag`) garantindo alinhamento exato de colunas entre treino e teste, resultando em **122 atributos de entrada**.
4. **Divisão Treino/Validação e Z-score:** O arquivo `KDDTrain+.txt` foi dividido de forma estratificada em $80\%$ treino (**100.778 amostras**) e $20\%$ validação (**25.195 amostras**). Os 38 atributos numéricos foram padronizados via Z-score usando média e desvio padrão ajustados unicamente sobre o conjunto de treino.
5. **DataLoaders:** Encapsulamento em `TensorDataset` e `DataLoader` com mini-batches de tamanho `256`, mantendo `shuffle=True` apenas no treino e `shuffle=False` na validação e no teste.

---

## 2. Análise das Tarefas Solicitadas

### Tarefa 1 e 2: Implementação em PyTorch e Comparação de Topologias (50 Épocas)

As arquiteturas foram implementadas herdando de `nn.Module` com função de ativação `ReLU` nas camadas ocultas e **1 neurônio linear sem ativação na saída** (pois a função de perda `BCEWithLogitsLoss` aplica internamente a sigmoide com maior estabilidade numérica). Todas foram treinadas na GPU (`cuda`) com otimizador `Adam` (`lr = 1e-3`) por 50 épocas:

| Topologia Testada | Loss Treino Final | Loss Validação Final | Melhor Loss Validação | Época Selecionada (Early Stopping) |
| :--- | :---: | :---: | :---: | :---: |
| `1 camada [64]` | 0.00900 | 0.01081 | 0.00982 | 49 |
| **`2 camadas [128, 64]`** | **0.00519** | **0.00975** | **0.00930** | **45** |
| `3 camadas [256, 128, 64]` | 0.00496 | 0.01633 | 0.01256 | 29 |

![Comparação de topologias na validação](graficos/comparacao_topologias_val_loss.png)

![Curvas de Loss da melhor topologia](graficos/curvas_loss_mlp.png)

**Análise de Topologia e Parada Antecipada:**  
- A topologia **`2 camadas [128, 64]`** alcançou a menor `loss` de validação (**`0.00930`**) na **época 45**, equilibrando bem capacidade de representação e generalização.
- A rede mais profunda (**`3 camadas [256, 128, 64]`**) mostrou um comportamento típico de **overfitting**: continuou derrubando o erro no treino até `0.00496`, mas na validação começou a subir após a época 29 (`0.01256`) chegando a `0.01633` na época 50. Isso confirma a importância da **parada antecipada (*early stopping*)** salvando os pesos da época com menor perda de validação.

---

### Tarefa 3: Avaliação Final no Conjunto de Teste (`KDDTest+.txt`)

Utilizando os pesos da rede `[128, 64]` restaurados da época 45 e aplicando a função sigmoide com limiar `0.5` sobre as **22.544** amostras de teste (`9.711` normais e `12.833` ataques):

| Métrica (Classe Ataque `1`) | Valor Obtido |
| :--- | :---: |
| **Acurácia Global** | **0.7900** ($79.00\%$) |
| **Precisão** | **0.9268** ($92.68\%$) |
| **Recall** | **0.6852** ($68.52\%$) |
| **F1-Score** | **0.7879** ($78.79\%$) |

Métricas detalhadas por classe:
- **Normal (`0`, suporte 9.711):** Precisão `0.6906` | Recall `0.9285` | F1-Score `0.7921`
- **Ataque (`1`, suporte 12.833):** Precisão `0.9268` | Recall `0.6852` | F1-Score `0.7879`

![Matriz de confusão MLP](graficos/matriz_confusao_mlp.png)

Matriz de Confusão Numérica:
- **Real: Normal (`0`)** $\rightarrow$ **9.017** previstos como Normais (TN), **694** previstos como Ataques (FP).
- **Real: Ataque (`1`)** $\rightarrow$ **4.040** previstos como Normais (FN), **8.793** previstos como Ataques (TP).

Apesar da `loss` na validação ter sido muito baixa (`0.00930`), o `KDDTest+.txt` contém tipos de ataques que não constam no `KDDTrain+.txt` e uma proporção maior de tráfego malicioso (`56.92%`), o que explica a queda do Recall para `68.52%` quando mantido o corte padrão em `0.5`.

---

### Tarefa 4: Falso Negativo vs. Falso Positivo e Limiar de Decisão

**Qual tipo de erro é mais crítico em um IDS em produção?**  
O **Falso Negativo** (um ataque classificado como conexão normal, equivalente aos **4.040** casos observados no teste) é muito mais grave do que o **Falso Positivo** (`694` casos). Quando ocorre um falso negativo, uma invasão, varredura de portas, exfiltração de dados ou ataque DoS atravessa a rede sem gerar nenhum alerta nem bloqueio. Já o falso positivo apenas sinaliza ou bloqueia temporariamente um tráfego legítimo para verificação.

**Como isso afeta a definição do limiar de decisão?**  
Com o limiar fixado em `0.5`, o modelo manteve alta precisão (`92.68%`), mas deixou passar `31.48%` dos ataques (`Recall = 68.52%`). Em ambiente operacional de IDS, recomenda-se **reduzir o limiar de decisão** abaixo de `0.5` (por exemplo, para `0.30` ou `0.35`). Isso faz a rede sinalizar conexões mesmo com probabilidade moderada de ataque, elevando o **Recall** e reduzindo os falsos negativos ao custo aceitável de gerar mais falsos alarmes para análise.
