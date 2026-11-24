# Sistema de Recomendação de Jogos Digitais

Projeto acadêmico desenvolvido com o objetivo de implementar e comparar técnicas de recomendação de jogos digitais utilizando Inteligência Artificial.

## Objetivo

Desenvolver um sistema de recomendação de jogos digitais utilizando duas abordagens:

- Filtragem baseada em conteúdo (Content-Based Filtering);
- Filtragem colaborativa (Collaborative Filtering);

O sistema utilizará características dos jogos e interações dos usuários para gerar recomendações personalizadas.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pytest

## Estrutura do projeto

```text
sistema-recomendacao-jogos/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── evaluation/
│   └── utils/
├── app/
├── tests/
├── requirements.txt
├── README.md
└── main.py
```

## Instalação

Clone o repositório e crie um ambiente virtual:

```bash
py -m venv .venv
```

Ative o ambiente virtual:

```bash
.venv\Scripts\activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

## Execução

Para iniciar a aplicação:

```bash
streamlit run app/main.py
```

## Testes

Para executar os testes automatizados:

```bash
pytest
```

## Status do projeto

Em desenvolvimento.
