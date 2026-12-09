import streamlit as st

from app.components import load_content_model

def show_content_page():

    st.title("🎯 Recomendação baseada em conteúdo")

    st.write(
        """
        Selecione um jogo para encontrar outros títulos
        com características semelhantes.
        """
    )

    model = load_content_model()

    games = model.games.sort_values("app_name")

    game_options = {
        f"{row['app_name']} (ID: {row['id']})": str(row["id"])
        for _, row in games.iterrows()
    }

    selected_game = st.selectbox(
        "Escolha um jogo:",
        options=list(game_options.keys()),
        index=None,
        placeholder="Digite o nome de um jogo..."
    )

    top_n = st.slider(
        "Quantidade de recomendações:",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Buscar recomendações", type="primary"):

        if selected_game is None:
            st.warning("Selecione um jogo primeiro.")

        else:
            game_id = game_options[selected_game]

            recommendations = model.recommend(
                game_id=game_id,
                top_n=top_n
            )

            st.subheader("Jogos recomendados")

            if recommendations.empty:
                st.info("Nenhuma recomendação encontrada.")

            else:
                for _, game in recommendations.iterrows():

                    game_image = (
                        f"https://shared.akamai.steamstatic.com/"
                        f"store_item_assets/steam/apps/{game['id']}/header.jpg"
                    )

                    with st.container(border=True):

                        col1, col2 = st.columns([1, 3])

                        with col1:
                            st.image(
                                game_image,
                                use_container_width=True
                            )

                        with col2:
                            st.subheader(game["app_name"])

                            st.write(
                                f"**Similaridade:** {game['similarity']:.4f}"
                            )

                            st.write(
                                f"**Gêneros:** {game['genres'] or 'Não informado'}"
                            )

                            st.write(
                                f"**Tags:** {game['tags'] or 'Não informado'}"
                            )
