import streamlit as st

from app.content_page import show_content_page
from app.collaborative_page import show_collaborative_page
from app.comparison_page import show_comparison_page

st.set_page_config(
    page_title="Sistema de Recomendação de Jogos",
    page_icon="🎮",
    layout="wide"
)

if "page" not in st.session_state:
    st.session_state.page = "inicio"

def go_to(page):
    st.session_state.page = page

if st.session_state.page == "inicio":

    st.title("🎮 Sistema de Recomendação de Jogos")

    st.write(
        """
        Bem-vindo ao sistema de recomendação de jogos digitais!

        Este projeto utiliza duas técnicas de recomendação de Inteligência Artificial:

            - Filtragem baseada em conteúdo;
            - Filtragem colaborativa.
            
        Escolha uma das opções abaixo para descobrir jogos que podem combinar com suas preferências.
    
        """
    )

    st.subheader("Escolha uma forma de recomendação")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("🎯 Baseada em conteúdo")

            st.write(
                """
                Encontre jogos semelhantes a outros títulos,
                considerando características como gêneros,
                tags e categorias.
                """
            )

            if st.button(
                "Explorar recomendações",
                key="content",
                use_container_width=True
            ):
                go_to("conteudo")
                st.rerun()

    with col2:
        with st.container(border=True):
            st.subheader("👥 Filtragem colaborativa")

            st.write(
                """
                Descubra jogos com base nos padrões de avaliações
                e preferências de outros usuários.
                """
            )

            if st.button(
                "Explorar recomendações",
                key="collaborative",
                use_container_width=True
            ):
                go_to("colaborativa")
                st.rerun()

    st.subheader("📊 Comparação dos modelos")

    st.write(
        "Visualize os resultados obtidos nos experimentos "
        "e compare o desempenho dos algoritmos."
    )

    if st.button(
        "Ver comparação",
        use_container_width=True
    ):
        go_to("comparacao")
        st.rerun()

elif st.session_state.page == "conteudo":

    if st.button("← Voltar ao início"):
        go_to("inicio")
        st.rerun()

    show_content_page()

elif st.session_state.page == "colaborativa":

    if st.button("← Voltar ao início"):
        go_to("inicio")
        st.rerun()

    show_collaborative_page()

elif st.session_state.page == "comparacao":

    if st.button("← Voltar ao início"):
        go_to("inicio")
        st.rerun()

    show_comparison_page()
