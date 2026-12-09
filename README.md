# 🎮 Sistema de Recomendação de Jogos Digitais

Projeto acadêmico desenvolvido para a disciplina de Inteligência Artificial, com o objetivo de implementar e comparar duas técnicas de recomendação de jogos digitais utilizando dados da plataforma Steam.

O sistema permite gerar recomendações personalizadas por meio de dois modelos independentes e visualizar uma comparação entre seus resultados.

## 🎯 Objetivo

Implementar e avaliar duas abordagens de sistemas de recomendação:

- **Filtragem baseada em conteúdo (Content-Based Filtering):** recomenda jogos considerando suas características, como gêneros, tags, especificações, desenvolvedor e publicadora.
- **Filtragem colaborativa (Collaborative Filtering):** recomenda jogos considerando os padrões de interações positivas dos usuários.

O projeto também possui uma interface gráfica que permite testar os modelos e visualizar os resultados obtidos.

## 🛠️ Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pytest

## 🧠 Modelos implementados

### Filtragem baseada em conteúdo

Utiliza o método TF-IDF para transformar as características textuais dos jogos em representações numéricas. Em seguida, utiliza a similaridade do cosseno para identificar jogos com características semelhantes.

### Filtragem colaborativa

Utiliza uma matriz usuário-jogo construída a partir das interações positivas. A similaridade do cosseno é aplicada para identificar jogos com padrões semelhantes de recomendações entre os usuários.

## 📊 Avaliação dos modelos

Os modelos foram avaliados utilizando a estratégia *leave-one-out*, com separação dos dados em conjuntos de treinamento e teste.

Foram utilizadas as seguintes métricas:

- Precision@10;
- Recall@10;
- NDCG@10;
- Cobertura do catálogo (Catalog Coverage).

A comparação direta dos modelos considera os mesmos 9.430 usuários avaliados pelas duas abordagens.

| Métrica | Baseada em conteúdo | Colaborativa |
|---|---:|---:|
| Precision@10 | 0,0082 | 0,0113 |
| Recall@10 | 0,0824 | 0,1135 |
| NDCG@10 | 0,0417 | 0,0633 |

Os resultados indicaram desempenho superior da filtragem colaborativa nas três métricas de avaliação utilizadas.

## 📁 Estrutura do projeto

```text
sistema-recomendacao-jogos/
├── data/
│   ├── raw/
│   └── processed/
│       ├── steam_interactions.csv
│       ├── steam_games_processed.csv
│       └── comparison_results.json
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── evaluation/
│   └── utils/
├── app/
│   ├── main.py
│   ├── components.py
│   ├── content_page.py
│   ├── collaborative_page.py
│   └── comparison_page.py
├── tests/
├── requirements.txt
├── README.md
└── main.py
```

## 💻 Instalação

### 1. Clonar o repositório

```bash
git clone URL_DO_REPOSITORIO
```

Entre na pasta do projeto:

```bash
cd sistema-recomendacao-jogos
```

### 2. Criar o ambiente virtual

```bash
py -m venv .venv
```

### 3. Ativar o ambiente virtual

No Windows:

```bash
.venv\Scripts\activate
```

### 4. Instalar as dependências

```bash
python -m pip install -r requirements.txt
```

## ▶️ Execução

Após instalar as dependências, execute:

```bash
python -m streamlit run app/main.py
```

A aplicação será aberta no navegador, permitindo acessar as funcionalidades de recomendação e comparação dos modelos.

## 🧪 Testes

Para executar os testes automatizados:

```bash
python -m pytest
```

## 📌 Fonte dos dados

Os dados utilizados foram obtidos a partir do conjunto público de dados da Steam disponibilizado pelo laboratório de pesquisa da Universidade da Califórnia em San Diego (UCSD).

Foram utilizados dados de interações entre usuários e jogos, além de informações descritivas dos títulos.

Os arquivos processados necessários para executar a aplicação estão disponíveis no diretório `data/processed/`.

## 📍 Status do projeto

**Concluído.**

Projeto acadêmico desenvolvido para fins de estudo, implementação e comparação de técnicas de sistemas de recomendação.