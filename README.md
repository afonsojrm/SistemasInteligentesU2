# Sistemas Inteligentes - Projetos de Redes Neurais

Implementação prática de modelos de Redes Neurais Artificiais para a Unidade 2 da disciplina de Sistemas Inteligentes (UFERSA - Semestre 2026.2).

Cada diretório foi estruturado com o respectivo **Jupyter Notebook (`.ipynb`)** com execução passo a passo em células individuais, figuras salvas em `graficos/` e relatório técnico em Markdown com as análises solicitadas.

---

## Estrutura do Repositório

```text
.
├── .gitignore                         <- Regras para ignorar caches e datasets locais pesados
├── requirements.txt                   <- Dependências do projeto
│
├── problema_1_adaline/                <- Classificação de retornos de radar ionosférico (Adaline)
│   ├── graficos/                      <- Curvas de convergência por taxa de aprendizagem e matriz de confusão
│   ├── problema_1.ipynb               <- Execução interativa passo a passo
│   └── relatorio.md                   <- Justificativa algébrica, análise das taxas e métricas no teste
│
├── problema_2_mlp/                    <- Detecção de ataques em redes de computadores (MLP em PyTorch)
│   ├── graficos/                      <- Comparação de topologias, curvas de loss e matriz de confusão
│   ├── problema_2.ipynb               <- Execução interativa passo a passo (GPU/CUDA)
│   └── relatorio.md                   <- Análise de topologias, overfitting, métricas e limiar de decisão
│
└── problema_3_cnn/                    <- Classificação de uso e cobertura do solo em satélite (CNN em PyTorch)
    ├── graficos/                      <- Distribuição das classes, exemplos, curvas, confusões e erros
    ├── problema_3.ipynb               <- Execução interativa passo a passo (GPU/CUDA)
    └── relatorio.md                   <- Avaliação base, análise dos erros e efeito do Data Augmentation
```

---

## Como Executar

### 1. Instalação das Dependências

No terminal, instale os pacotes necessários:

```bash
pip install -r requirements.txt
```

### 2. Execução dos Notebooks

Os três notebooks realizam o download automático dos seus respectivos datasets (`Ionosphere`, `NSL-KDD` e `EuroSAT RGB`) e podem ser abertos e executados diretamente pelo **Google Colab** (recomendado com GPU para os Problemas 2 e 3), **VS Code** ou **Jupyter Lab / Notebook**:

1. No Colab ou VS Code, abra o arquivo `.ipynb` do problema desejado.
2. Caso rode localmente no VS Code, selecione o ambiente Python em `Select Kernel`.
3. Execute célula a célula com `Shift + Enter` ou clique em **Run All** para rodar todas em sequência.

> **Nota:** Todos os notebooks já foram pré-executados (os Problemas 2 e 3 em GPU NVIDIA via Google Colab) e salvos com as tabelas e gráficos renderizados. Ao visualizá-los diretamente no GitHub ou no VS Code, todos os resultados já aparecem imediatamente.

---

## Resumo dos Modelos e Resultados

| Problema | Modelo | Base de Dados | Configuração Escolhida | Métrica Principal (Teste) | Destaque Técnico |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Ionosphere** | Rede Adaline (`SGDClassifier`) | UCI Ionosphere (`351` amostras, `33` atributos úteis) | $\eta = 0.001$, $N = 200$ épocas | Acurácia $= 91.55\%$<br>Recall `bad` $= 76.00\%$ | Normalização Z-score estabiliza a Regra Delta; 6 retornos `bad` classificados como `good`. |
| **2. NSL-KDD** | MLP (`PyTorch`) | NSL-KDD (`125.973` treino / `22.544` teste, `122` atributos) | `[128, 64]` (ReLU), época `45` | Acurácia $= 79.00\%$<br>Precisão $= 92.68\%$<br>Recall $= 68.52\%$ | Parada antecipada evita overfitting da rede `[256, 128, 64]`; reduzir o limiar abaixo de `0.5` reduz falsos negativos. |
| **3. EuroSAT RGB** | CNN (`PyTorch`) | EuroSAT Sentinel-2 (`27.000` imagens, `10` classes) | 3 blocos Conv + MaxPool, com Data Augmentation (época `27`) | Acurácia $= 93.98\%$<br>F1 Macro $= 0.9389$ | Flips e rotações derrubaram o gap treino-validação de `0.1173` para `0.0170` e subiram a acurácia em `+3.81` p.p. |
