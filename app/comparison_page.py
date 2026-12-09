import json
import streamlit as st
import pandas as pd

from src.utils.config import DATA_PROCESSED_DIR

@st.cache_data
def load_comparison_results():

    results_path = DATA_PROCESSED_DIR / "comparison_results.json"

    with open(results_path, "r", encoding="utf-8") as file:
        return json.load(file)

def show_comparison_page():

    st.title("📊 Comparação dos modelos")

    st.write(
        """
        Esta página apresenta uma comparação entre os modelos
        de filtragem baseada em conteúdo e filtragem colaborativa,
        utilizando métricas de avaliação de sistemas de recomendação.
        """
    )

    try:
        results = load_comparison_results()

    except FileNotFoundError:
        st.error(
            "Arquivo de resultados não encontrado. "
            "Execute notebooks/compare_models.py primeiro."
        )
        return

    st.subheader("Dados da avaliação")

    st.metric(
        "Usuários avaliados pelos dois modelos",
        f"{results['evaluated_users']:,}".replace(",", ".")
    )

    metrics = pd.DataFrame(
        results["metrics"]
    ).T

    st.subheader("Resultados das avaliações")

    st.dataframe(
        metrics.style.format("{:.4f}"),
        use_container_width=True
    )

    st.subheader("Comparação visual das métricas")

    st.bar_chart(metrics)

    st.subheader("Cobertura dos catálogos")

    coverage = results["catalog_coverage"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Filtragem colaborativa",
            f"{coverage['Filtragem colaborativa']:.2%}"
        )

    with col2:
        st.metric(
            "Filtragem baseada em conteúdo",
            f"{coverage['Filtragem baseada em conteúdo']:.2%}"
        )

    st.info(results["coverage_note"])

    st.subheader("Análise dos resultados")

    st.markdown(
        """
        **Precision@10**

        Mede a proporção de jogos relevantes entre os 10 jogos
        recomendados.

        **Recall@10**

        Mede a proporção de jogos relevantes recuperados entre
        os 10 recomendados.

        **NDCG@10**

        Avalia a qualidade da ordenação das recomendações,
        considerando a posição dos jogos relevantes na lista.
        """
    )

    st.subheader("Conclusão")

    st.write(
        """
        Nos experimentos realizados, a filtragem colaborativa
        apresentou resultados superiores nas três métricas de
        desempenho avaliadas.

        Além disso, apresentou maior cobertura do catálogo,
        demonstrando que conseguiu disponibilizar recomendações
        de uma variedade maior de jogos dentro de seu catálogo.

        Portanto, considerando a configuração experimental e
        a base de dados utilizadas, a filtragem colaborativa
        apresentou o melhor desempenho geral.
        """
    )
