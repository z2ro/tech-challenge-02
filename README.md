# Purchase Propensity Classifier

Sistema preditivo de classificação binária para estimar a propensão de compra de usuários de e-commerce a partir do comportamento de navegação.

## Visão Geral

O projeto utiliza o **Online Shoppers Purchasing Intention Dataset**, disponibilizado pela UCI Machine Learning Repository.

A variável-alvo é `Revenue`, que indica se uma sessão de navegação terminou ou não em uma compra.

O objetivo de negócio é identificar sessões com maior probabilidade de conversão, permitindo priorizar ações comerciais e de marketing.

Além da modelagem preditiva, o projeto foi desenvolvido com foco em Engenharia de Machine Learning, incluindo:

- organização modular e Clean Code;
- gerenciamento de dependências com Poetry;
- versionamento de dados e pipeline com DVC;
- treinamento com Scikit-Learn;
- rastreamento de experimentos com MLflow;
- Model Registry;
- containerização com Docker;
- testes automatizados;
- reprodutibilidade.

Dataset oficial:

https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset

---

## Resultados

Na execução de referência utilizando o dataset real e `random_state=42`, o melhor modelo foi o `RandomForestClassifier`.

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.8674 |
| F1-score da classe positiva | 0.6434 |
| PR-AUC | 0.71333 |
| ROC-AUC | 0.92094 |

O modelo selecionado foi registrado no MLflow Model Registry como:

- **Registered Model:** `purchase-propensity-classifier`
- **Alias:** `champion`
- **Status validado:** `READY`

Os resultados podem ser consultados por:

```bash
poetry run dvc metrics show
```

Os valores apresentados representam uma execução real do pipeline e não são métricas fixadas no código.

---

## Arquitetura

Fluxo principal:

```text
download
   |
   v
preprocess
   |
   v
train / evaluate
   |
   +------> MLflow Tracking
                  |
                  +------> Model Registry
                            (registro explícito)
```

O pipeline DVC é composto pelos seguintes estágios:

```text
download -> preprocess -> train
```

O registro no MLflow Model Registry é mantido separado da reprodução padrão do DVC para evitar que um simples `dvc repro` crie novas versões do modelo.

---

## Estrutura do Projeto

```text
data/
├── raw/                  dados brutos
└── processed/            dados preparados para treino e teste

models/                   modelos locais

reports/
├── metrics/              métricas
├── figures/              gráficos
└── classification_report.json

scripts/                  wrappers e scripts operacionais

src/
└── purchase_propensity/
    ├── config.py         configurações e caminhos
    ├── logging_config.py
    ├── data/
    │   ├── download.py
    │   ├── ingestion.py
    │   ├── validation.py
    │   └── preprocessing.py
    ├── features/
    │   └── build_features.py
    ├── modeling/
    │   ├── train.py
    │   ├── evaluate.py
    │   ├── registry.py
    │   └── predict.py
    └── cli.py            interface de linha de comando

tests/
├── unit/
└── integration/

Dockerfile
docker-compose.yml
dvc.yaml
dvc.lock
params.yaml
pyproject.toml
poetry.lock
.env.example
README.md
```

---

## Pré-Requisitos

- Python 3.12
- Poetry
- Docker
- Docker Compose

O DVC é instalado como dependência do projeto através do Poetry.

---

## Instalação

Instale todas as dependências:

```bash
poetry install
```

Crie o arquivo local de variáveis de ambiente, caso queira customizar as configurações:

```bash
cp .env.example .env
```

O arquivo `.env` não deve ser versionado.

---

## Dataset

O arquivo bruto esperado pelo projeto é:

```text
data/raw/online_shoppers_intention.csv
```

O download pode ser realizado automaticamente:

```bash
poetry run purchase-propensity download
```

O dataset real possui:

```text
12.330 registros
18 colunas
```

Distribuição da variável-alvo `Revenue`:

```text
False: 10.422
True:   1.908
```

Essa distribuição evidencia o desbalanceamento entre sessões que resultaram ou não em compra.

Caso o download automático não esteja disponível, o dataset pode ser obtido diretamente pela UCI e colocado no caminho esperado.

Os dados brutos não devem ser versionados diretamente pelo Git.

---

## Reprodutibilidade

O projeto utiliza `random_state=42` nas operações estocásticas relevantes, incluindo:

- divisão treino/teste;
- validação cruzada;
- modelos;
- busca de hiperparâmetros.

Os principais parâmetros do pipeline são centralizados em:

```text
params.yaml
```

O DVC rastreia dependências, parâmetros e outputs, permitindo reproduzir o pipeline por:

```bash
poetry run dvc repro
```

Quando nenhum arquivo, parâmetro ou dependência foi alterado, o DVC identifica que os estágios já estão atualizados e evita processamento desnecessário.

---

## Pipeline DVC

Visualizar o DAG:

```bash
poetry run dvc dag
```

Resultado esperado:

```text
download
   |
preprocess
   |
train
```

Executar o pipeline:

```bash
poetry run dvc repro
```

Verificar status:

```bash
poetry run dvc status
```

Visualizar métricas:

```bash
poetry run dvc metrics show
```

O `dvc repro` executa:

1. download;
2. preprocessamento;
3. treinamento e avaliação.

Por padrão, esse comando **não modifica o MLflow Model Registry**.

### Versionamento dos artefatos

Datasets e modelos grandes são controlados pelo DVC e não devem ser armazenados diretamente no Git.

Arquivos pequenos de métricas e relatórios são declarados no `dvc.yaml` com `cache: false` e podem ser versionados pelo Git:

```text
reports/metrics/metrics.json
reports/metrics/model_comparison.json
reports/classification_report.json
reports/figures/confusion_matrix.png
```

### Configurando um DVC Remote

Exemplo com S3:

```bash
poetry run dvc remote add -d storage s3://bucket/path
poetry run dvc push
```

Um remote externo não é necessário para executar localmente o Tech Challenge.

---

## Execução Sem DVC

As etapas podem ser executadas individualmente pela CLI.

### Download

```bash
poetry run purchase-propensity download
```

### Pré-processamento

```bash
poetry run purchase-propensity preprocess
```

### Treinamento

```bash
poetry run purchase-propensity train
```

O treinamento padrão realiza os experimentos sem criar uma nova versão no Model Registry.

### Pipeline completo

```bash
poetry run purchase-propensity pipeline
```

### Pipeline com registro do melhor modelo

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 \
poetry run purchase-propensity pipeline --register
```

---

## Modelagem

Foram avaliados dois modelos clássicos de classificação.

### Logistic Regression

```text
LogisticRegression
class_weight="balanced"
```

### Random Forest

```text
RandomForestClassifier
class_weight="balanced"
```

A seleção de hiperparâmetros utiliza:

- `GridSearchCV`;
- validação cruzada estratificada;
- seed fixa.

---

## Métricas

Como o dataset apresenta desbalanceamento entre as classes, a métrica principal utilizada para seleção do melhor modelo é **PR-AUC**.

Também são calculadas:

- Accuracy;
- Precision;
- Recall;
- F1-score;
- ROC-AUC;
- PR-AUC;
- matriz de confusão;
- classification report.

Arquivos gerados:

```text
reports/metrics/metrics.json
reports/metrics/model_comparison.json
reports/classification_report.json
reports/figures/confusion_matrix.png
```

Na execução de referência:

```text
Melhor modelo: random_forest

PR-AUC:  0.71333132084436
ROC-AUC: 0.920940901005919
F1:      0.64340239912759
Accuracy: 0.8674
```

A PR-AUC foi escolhida como métrica principal porque representa melhor o desempenho sobre a classe positiva em um problema desbalanceado.

---

## MLflow Tracking

O MLflow é utilizado para registrar:

- uma run por modelo;
- parâmetros;
- métricas;
- tags;
- artefatos;
- matriz de confusão;
- classification report;
- pipeline completo do Scikit-Learn.

### Iniciar o servidor

```bash
make mlflow
```

Ou através do Docker Compose:

```bash
docker compose up -d mlflow
```

Interface web:

```text
http://localhost:5000
```

---

## MLflow no Host e no Docker

Existem duas formas diferentes de acessar o servidor MLflow.

### Comandos executados no host

Quando o MLflow está rodando via Docker Compose e o comando é executado na máquina local:

```text
MLFLOW_TRACKING_URI=http://localhost:5000
```

Exemplo:

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 \
poetry run purchase-propensity registry-status
```

### Comunicação entre containers

Dentro do Docker Compose:

```text
MLFLOW_TRACKING_URI=http://mlflow:5000
```

Resumo:

```text
Host      -> http://localhost:5000
Container -> http://mlflow:5000
```

---

## Model Registry

O melhor modelo pode ser registrado explicitamente após o treinamento.

### Treinar e registrar

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 \
poetry run purchase-propensity train --register
```

Também existe o comando:

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 \
poetry run purchase-propensity register
```

O modelo é registrado como:

```text
purchase-propensity-classifier
```

A melhor versão recebe o alias:

```text
champion
```

O projeto utiliza aliases em vez dos antigos stages depreciados do MLflow.

### Consultar o Registry

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 \
poetry run purchase-propensity registry-status
```

Exemplo de estado validado:

```text
Registered Model:
purchase-propensity-classifier

Alias:
champion

Status:
READY
```

Na interface web do MLflow:

1. acesse `http://localhost:5000`;
2. abra **Models**;
3. selecione `purchase-propensity-classifier`;
4. confira a versão que possui o alias `champion`.

---

## Predição

Predição em lote:

```bash
poetry run purchase-propensity predict \
  --input input.csv \
  --output predictions.csv
```

O CSV de entrada deve conter as mesmas features esperadas pelo pipeline e não precisa conter a coluna `Revenue`.

O pipeline realiza validação das colunas antes de executar a inferência.

---

## Docker

### Build

```bash
docker compose build
```

### Subir o ambiente

```bash
docker compose up
```

Ou em background:

```bash
docker compose up -d
```

O Compose possui dois serviços principais:

```text
mlflow
trainer
```

### MLflow

O serviço:

- expõe a porta `5000`;
- utiliza SQLite;
- mantém armazenamento persistente;
- possui healthcheck.

### Trainer

O serviço:

- aguarda o MLflow ficar saudável;
- baixa o dataset;
- executa o preprocessamento;
- treina os modelos;
- registra os experimentos;
- seleciona o melhor modelo;
- registra o modelo vencedor quando configurado.

Uma execução completa bem-sucedida deve apresentar:

```text
mlflow   healthy
trainer  Exited (0)
```

### Encerrar

```bash
docker compose down
```

### Limitação

SQLite é suficiente para execução local e demonstração acadêmica.

Em um ambiente produtivo, seria recomendável utilizar:

- PostgreSQL ou outro banco gerenciado;
- artifact store compartilhado;
- armazenamento remoto;
- infraestrutura escalável.

---

## Testes e Qualidade

O projeto possui testes unitários e de integração.

Estado atual:

```text
62 testes automatizados
100% de cobertura de statements
100% de cobertura de branches
```

Resultado da execução de referência:

```text
62 passed
445 statements
0 missing
66 branches
0 partial
100% coverage
```

### Executar testes

```bash
poetry run pytest
```

### Ruff

```bash
poetry run ruff check .
```

### Formatação

```bash
poetry run ruff format --check .
```

### MyPy

```bash
poetry run mypy src
```

### Qualidade completa

```bash
make quality
```

A configuração de cobertura exige:

```text
fail_under = 100
branch = true
```

---

## Makefile

Comandos disponíveis:

```text
make install

make download
make preprocess
make train

make register
make registry-status

make evaluate
make pipeline

make test
make lint
make format
make typecheck
make quality

make mlflow

make docker-build
make docker-up
make docker-down

make clean
```

---

## Limitações

- A busca de hiperparâmetros foi mantida pequena para permitir execução razoável em máquinas acadêmicas.
- O modelo utiliza apenas features disponíveis no dataset.
- O backend local do MLflow utiliza SQLite.
- O projeto ainda não possui DVC Remote configurado por padrão.
- O alerta do MLflow relacionado a schemas com colunas inteiras pode aparecer em algumas versões da biblioteca.
- O projeto não implementa monitoramento de drift em produção.
- O projeto não realiza deploy em ambiente de nuvem.