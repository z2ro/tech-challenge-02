# Purchase Propensity Classifier

Sistema preditivo de classificação binária para estimar a propensão de compra
de usuários de e-commerce a partir de comportamento de navegação.

## Visão Geral

O projeto usa o dataset **Online Shoppers Purchasing Intention Dataset** da UCI
Machine Learning Repository. A variável-alvo é `Revenue`, que indica se a sessão
terminou em compra.

Objetivo de negócio: priorizar ações comerciais e de marketing para sessões com
maior probabilidade de conversão, mantendo um pipeline reprodutível e auditável.

Fonte oficial: https://archive.ics.uci.edu/dataset/468/online%20shoppers%20purchasing%20intention%20dataset

## Arquitetura

```text
download -> preprocess -> train/evaluate -> MLflow Tracking
                                     \-> registro explícito no Model Registry
```

Estrutura principal:

```text
data/                 dados raw/processed gerenciados por DVC
models/               modelo local serializado
reports/              métricas, relatório e matriz de confusão
scripts/              wrappers operacionais
src/purchase_propensity/
  config.py           configurações e caminhos relativos
  data/               download, ingestão, validação, preprocessing
  features/           geração de splits processados
  modeling/           treino, avaliação, registry e predição
  cli.py              interface de linha de comando
tests/                testes unitários e integração
```

## Pré-Requisitos

- Python 3.12
- Poetry
- Docker e Docker Compose, para execução containerizada
- DVC, instalado pelo Poetry como dependência do projeto

## Instalação

```bash
poetry install
```

Copie as variáveis de ambiente se quiser customizar MLflow:

```bash
cp .env.example .env
```

## Dataset

O arquivo bruto esperado é:

```text
data/raw/online_shoppers_intention.csv
```

Baixe automaticamente:

```bash
poetry run purchase-propensity download
```

Se a rede estiver indisponível, baixe manualmente o CSV da UCI e coloque no
caminho acima. O arquivo bruto não deve ser versionado no Git; ele é controlado
por DVC.

## Execução Com DVC

```bash
dvc repro
dvc status
```

O comando `dvc repro` executa download, preprocessamento e treino sem alterar o
MLflow Model Registry. Isso mantém a reprodução do pipeline livre de efeitos
colaterais de registro.

Os datasets e modelos grandes são controlados por DVC e não devem ser
versionados diretamente no Git. Os arquivos pequenos de métricas e relatórios
ficam declarados no `dvc.yaml` com `cache: false` e são versionáveis no Git:

- `reports/metrics/metrics.json`
- `reports/metrics/model_comparison.json`
- `reports/classification_report.json`
- `reports/figures/confusion_matrix.png`, quando mantiver tamanho adequado

Para adicionar um remote posteriormente:

```bash
dvc remote add -d storage s3://bucket/path
dvc push
```

## Execução Sem DVC

```bash
poetry run purchase-propensity download
poetry run purchase-propensity preprocess
poetry run purchase-propensity train
```

O treino padrão não registra novas versões no Registry. Para registrar
explicitamente o melhor modelo:

```bash
poetry run purchase-propensity train --register
```

Predição em lote:

```bash
poetry run purchase-propensity predict --input input.csv --output predictions.csv
```

O CSV de entrada precisa conter as mesmas colunas de features do dataset, sem a
coluna `Revenue`.

## MLflow

Servidor local:

```bash
make mlflow
```

Interface:

```text
http://localhost:5000
```

O treino cria uma run por modelo, registra parâmetros, métricas, tags,
artefatos, matriz de confusão, relatório de classificação e o pipeline completo
do Scikit-Learn. O Model Registry só é alterado por comando explícito:

```bash
poetry run purchase-propensity train --register
```

ou pelo atalho equivalente:

```bash
poetry run purchase-propensity register
```

O comando registra o melhor modelo no Model Registry e atribui o alias
`champion`, evitando stages depreciados. Para consultar as versões e validar o
alias:

```bash
poetry run purchase-propensity registry-status
```

Na interface do MLflow, acesse `Models`, abra
`purchase-propensity-classifier` e confira a versão marcada com o alias
`champion`.

Variáveis relevantes:

```text
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=purchase-propensity
MLFLOW_REGISTERED_MODEL_NAME=purchase-propensity-classifier
RANDOM_STATE=42
```

## Modelagem

Modelos avaliados:

- `LogisticRegression` com `class_weight="balanced"`
- `RandomForestClassifier` com `class_weight="balanced"`

A seleção usa validação cruzada estratificada e `GridSearchCV`. A métrica
principal é **PR-AUC**, registrada como `pr_auc`, porque o dataset é
desbalanceado: no dataset real baixado pela UCI há 10.422 sessões negativas e
1.908 positivas. ROC-AUC também é reportada, mas PR-AUC reflete melhor o
desempenho na classe minoritária de compra.

Métricas geradas:

- `reports/metrics/metrics.json`
- `reports/metrics/model_comparison.json`
- `reports/classification_report.json`
- `reports/figures/confusion_matrix.png`

Última execução real via `dvc repro` neste ambiente:

- melhor modelo: `random_forest`
- `pr_auc`: `0.71333132084436`
- `roc_auc`: `0.920940901005919`
- `f1`: `0.64340239912759`

Esses valores não são fixos no README como promessa; são evidência da execução
local atual com o dataset real e `random_state=42`.

## Docker

Build:

```bash
docker compose build
```

Subir MLflow e trainer:

```bash
docker compose up
```

O serviço `mlflow` expõe a porta `5000`, usa SQLite e um volume persistente em
`/mlflow`. O serviço `trainer` aguarda o healthcheck do MLflow, executa o
pipeline completo e registra o melhor modelo no servidor.

Parar:

```bash
docker compose down
```

Limitação local: SQLite é simples e suficiente para o desafio; em produção seria
substituído por um banco gerenciado e artifact store compartilhado.

## Qualidade

```bash
poetry run ruff check .
poetry run ruff format --check .
poetry run mypy src
poetry run pytest --cov=src --cov-report=term-missing
```

Ou:

```bash
make quality
```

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

## Limitações

- A busca de hiperparâmetros é propositalmente pequena para manter execução
  razoável em máquinas acadêmicas.
- O pipeline não usa features externas ao dataset.
- O backend Docker usa SQLite, adequado para uso local e demonstração.
- O alerta de schema do MLflow sobre inteiros pode aparecer em algumas versões;
  o pipeline continua funcional.

## Próximos Passos

- Calibrar probabilidades e avaliar limiares por objetivo de negócio.
- Adicionar explainability com permutation importance ou SHAP.
- Configurar remote DVC real.
- Trocar SQLite por Postgres no MLflow para uso multiusuário.
- Adicionar monitoramento de drift.