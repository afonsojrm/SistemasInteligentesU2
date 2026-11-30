# Relatório - Problema 3: Rede CNN para Classificação de Uso e Cobertura do Solo

**Disciplina:** PAM0466 – Sistemas Inteligentes  
**Semestre:** 2026.2  
**Docente:** Pedro Thiago Valério de Souza  
**Dataset:** EuroSAT RGB (Sentinel-2) - 27.000 imagens (`64x64` pixels, 3 canais) em 10 classes

---

## 1. Descrição do Problema e Pré-processamento

Diferentemente de dados tabulares, imagens de satélite possuem estrutura espacial bidimensional que seria perdida caso fossem achatadas diretamente em vetores para uma MLP. Uma Rede Neural Convolucional (**CNN**) preserva as relações de vizinhança entre os pixels e aprende filtros espaciais de bordas, texturas e formas geométricas.

### Etapas de Pré-processamento realizadas:
1. **Distribuição das classes e balanceamento:** A versão RGB do EuroSAT conta com **27.000 imagens** distribuídas em **10 classes** de uso e cobertura do solo:

| Classe | Quantidade de Imagens |
| :--- | :---: |
| `AnnualCrop` | 3.000 |
| `Forest` | 3.000 |
| `HerbaceousVegetation` | 3.000 |
| `Residential` | 3.000 |
| `SeaLake` | 3.000 |
| `Highway` | 2.500 |
| `Industrial` | 2.500 |
| `PermanentCrop` | 2.500 |
| `River` | 2.500 |
| `Pasture` | 2.000 |

**O conjunto é balanceado?**  
O dataset é praticamente balanceado: todas as classes variam entre `2.000` (`Pasture`) e `3.000` imagens, com razão máxima de apenas `1.5x` entre a classe mais frequente e a menos frequente. Não há desbalanceamento severo que exija reamostragem ou ponderação na função de perda, bastando usar divisão estratificada para manter essas proporções nos subconjuntos.

![Distribuição das classes no EuroSAT](graficos/distribuicao_classes_eurosat.png)

![Grade de exemplos do EuroSAT](graficos/grade_exemplos_eurosat.png)

2. **Divisão estratificada e Z-score por canal:** Com semente fixa (`random_state=42`), os dados foram divididos em **$70\%$ treino (`18.900`)**, **$15\%$ validação (`4.050`)** e **$15\%$ teste (`4.050`)**. Convertendo os pixels para `[0, 1]`, calculou-se média e desvio padrão por canal **exclusivamente nas imagens de treino**:
   - **Média (R, G, B):** `[0.3439, 0.3800, 0.4075]`
   - **Desvio padrão (R, G, B):** `[0.2024, 0.1367, 0.1154]`
3. **DataLoaders:** Mini-batches de tamanho `64`, com embaralhamento (`shuffle=True`) apenas no treino.

---

## 2. Análise das Tarefas Solicitadas

### Tarefa 1 e 2: Topologia da CNN em PyTorch

A arquitetura recebe tensores `(3, 64, 64)` e aplica três blocos convolucionais seguidos de redução espacial e camadas densas:
1. `Conv2d(3, 32, kernel_size=3, stride=1, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` $\rightarrow$ `(32, 32, 32)`
2. `Conv2d(32, 64, kernel_size=3, stride=1, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` $\rightarrow$ `(64, 16, 16)`
3. `Conv2d(64, 128, kernel_size=3, stride=1, padding=1)` + `ReLU` + `MaxPool2d(2, 2)` $\rightarrow$ `(128, 8, 8)`
4. `Flatten()` (`8.192` elementos) $\rightarrow$ `Linear(8192, 128)` + `ReLU` $\rightarrow$ `Linear(128, 10)`

A saída possui 10 neurônios lineares sem `softmax`, pois a função de perda `CrossEntropyLoss` já combina internamente `LogSoftmax` e `NLLLoss`. O treinamento utilizou o otimizador `Adam` (`lr = 1e-3`) na GPU (`cuda`).

---

### Tarefa 3: Treinamento do Modelo Base e Análise de Overfitting (30 Épocas)

![Loss do modelo base](graficos/cnn_base_loss.png)

![Acurácia do modelo base](graficos/cnn_base_acuracia.png)

**Análise das curvas e parada antecipada:**  
As curvas mostram claramente **sobreajuste (*overfitting*)** após a primeira metade do treinamento:
- A menor perda de validação foi atingida na **época 11** (`Loss Val = 0.3598`, `Acc Val = 0.8993`, `Loss Tr = 0.0875`, `Acc Tr = 0.9699`).
- Da época 12 até a 30, a perda de treino seguiu caindo até `0.0151` (época 26, com acurácia de treino atingindo `0.9956` na época 23 e `0.9908` na época 30), enquanto a perda de validação passou a subir e oscilar forte até `0.7916` (época 27) e `0.7437` na época 30 (`Acc Val = 0.8736`).
- O afastamento final chegou a **`0.1173`** na acurácia e **`0.7152`** na `loss`.

Por esse motivo, a **parada antecipada** salvando os pesos da **época 11** foi essencial para evitar usar a rede já decorada do final do treino.

---

### Tarefa 4: Avaliação no Conjunto de Teste (Modelo Base)

Avaliação dos pesos da época 11 sobre as **4.050 imagens de teste**:

- **Acurácia Global:** **0.9017** ($90.17\%$)
- **Médias Macro:** Precisão **`0.8971`** | Recall **`0.9000`** | F1-Score **`0.8980`**

| Classe | Precisão | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| `AnnualCrop` | 0.9100 | 0.8533 | 0.8807 | 450 |
| `Forest` | 0.9708 | 0.9600 | 0.9654 | 450 |
| `HerbaceousVegetation` | 0.9031 | 0.8489 | 0.8751 | 450 |
| `Highway` | 0.8329 | 0.8240 | 0.8284 | 375 |
| `Industrial` | 0.9005 | 0.9653 | 0.9318 | 375 |
| `Pasture` | 0.8440 | 0.9200 | 0.8804 | 300 |
| `PermanentCrop` | 0.7959 | 0.8320 | 0.8136 | 375 |
| `Residential` | 0.9608 | 0.9800 | 0.9703 | 450 |
| `River` | 0.8757 | 0.8453 | 0.8602 | 375 |
| `SeaLake` | 0.9776 | 0.9711 | 0.9744 | 450 |

![Matriz de confusão do modelo base](graficos/cnn_base_matriz_confusao.png)

#### Os 3 pares de classes mais confundidos e análise dos erros:

1. **`HerbaceousVegetation` $\leftrightarrow$ `PermanentCrop` (`53` erros):** `28` imagens de vegetação herbácea previstas como cultura permanente e `25` no sentido oposto. Como visto nos dois primeiros exemplos da imagem de erros, ambas apresentam cobertura rasteira irregular entremeada de solo exposto; a `10 m/pixel`, a textura em escala `64x64` fica muito próxima sem bandas infravermelhas.
2. **`Highway` $\leftrightarrow$ `River` (`40` erros):** `18` rodovias confundidas com rios e `22` rios confundidos com rodovias. Nos dois exemplos centrais abaixo, rios estreitos de água escura atravessando áreas verdes formam exatamente uma faixa linear contínua muito semelhante a uma estrada vista de cima.
3. **`AnnualCrop` $\leftrightarrow$ `PermanentCrop` (`34` erros):** `26` de cultura anual previstas como permanente e `8` no sentido contrário. Nos dois exemplos da direita, ambas as classes dividem o terreno em talhões retangulares; dependendo da fase da lavoura e do solo arado exposto, a assinatura visual em RGB se confunde facilmente.

![Exemplos de erros do modelo base](graficos/cnn_base_exemplos_erros.png)

---

### Tarefa 5: Experimento com Data Augmentation e Comparação

Aplicou-se `RandomHorizontalFlip(p=0.5)`, `RandomVerticalFlip(p=0.5)` e `RandomRotation(degrees=30)` **exclusivamente no conjunto de treino**, mantendo os mesmos hiperparâmetros e critério de parada antecipada por 30 épocas.

![Loss com Data Augmentation](graficos/cnn_aug_loss.png)

![Acurácia com Data Augmentation](graficos/cnn_aug_acuracia.png)

Com o aumento de dados, as curvas acompanharam de perto durante todo o treino: a menor `loss` de validação chegou a **`0.1909`** na **época 27** (`Acc Val = 0.9360`), encerrando na época 30 com `Loss Tr = 0.1306`, `Loss Val = 0.2153`, `Acc Tr = 0.9543` e `Acc Val = 0.9373`.

#### Avaliação no Teste (Com Data Augmentation):
- **Acurácia Global:** **0.9398** ($93.98\%$)
- **Médias Macro:** Precisão **`0.9410`** | Recall **`0.9379`** | F1-Score **`0.9389`**

| Classe | Precisão | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| `AnnualCrop` | 0.9148 | 0.9311 | 0.9229 | 450 |
| `Forest` | 0.9734 | 0.9756 | 0.9745 | 450 |
| `HerbaceousVegetation` | 0.9062 | 0.9022 | 0.9042 | 450 |
| `Highway` | 0.9302 | 0.9600 | 0.9449 | 375 |
| `Industrial` | 0.9853 | 0.8960 | 0.9385 | 375 |
| `Pasture` | 0.9527 | 0.9400 | 0.9463 | 300 |
| `PermanentCrop` | 0.8995 | 0.8827 | 0.8910 | 375 |
| `Residential` | 0.9182 | 0.9978 | 0.9563 | 450 |
| `River` | 0.9605 | 0.9067 | 0.9328 | 375 |
| `SeaLake` | 0.9694 | 0.9867 | 0.9780 | 450 |

![Matriz de confusão com Data Augmentation](graficos/cnn_aug_matriz_confusao.png)

#### Comparação Direta: Modelo Base vs. Com Data Augmentation

| Critério Comparado | CNN Base (Sem Aug) | CNN com Data Augmentation |
| :--- | :---: | :---: |
| **Época selecionada pela parada antecipada** | 11 | **27** |
| **Gap final de Acurácia (`Treino - Validação`)** | 0.1173 | **0.0170** |
| **Gap final de Loss (`Validação - Treino`)** | 0.7152 | **0.0848** |
| **Acurácia no Teste** | 90.17% | **93.98%** ($+3.81$ p.p.) |
| **F1-Score Macro no Teste** | 0.8980 | **0.9389** ($+0.0409$) |
| **Erros `HerbaceousVegetation` $\leftrightarrow$ `PermanentCrop`** | 53 | **36** ($16 + 20$) |
| **Erros `Highway` $\leftrightarrow$ `River`** | 40 | **13** ($4 + 9$) |
| **Erros `AnnualCrop` $\leftrightarrow$ `PermanentCrop`** | 34 | **21** ($12 + 9$) |

**Justificativa sobre as transformações:**  
- **Por que são adequadas para imagens de satélite?** Imagens orbitais possuem tomada vertical (de cima para baixo), sem uma orientação fixa obrigatória (ao contrário de rostos humanos ou dígitos como `6` e `9`). Espelhamentos e rotações mantêm exatamente a mesma classe física (floresta, lavoura, rio) e obrigam a CNN a aprender padrões estruturais invariantes à orientação em vez de decorar o ângulo de uma amostra no treino.
- **Por que nunca aplicar na validação e no teste?** Validação e teste precisam representar a distribuição real e inalterada dos dados para fornecer uma medida reprodutível. Se transformações aleatórias fossem aplicadas durante a avaliação, as métricas oscilariam a cada execução e invalidariam a comparação justa entre modelos.
