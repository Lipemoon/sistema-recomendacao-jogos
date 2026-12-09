import streamlit as st

from app.components import (
    load_collaborative_model,
    load_games
)

def show_collaborative_page():

    st.title("👥 Recomendação colaborativa")

    st.write(
        """
        Selecione um usuário para encontrar jogos recomendados
        com base nas avaliações e interações de outros usuários
        com interesses semelhantes.
        """
    )

    model = load_collaborative_model()

    games = load_games().copy()

    users = sorted(
        model.interactions["user_id"].astype(str).unique()
    )

    selected_user = st.selectbox(
        "Selecione um usuário:",
        options=users,
        index=None,
        placeholder="Digite ou selecione um ID de usuário..."
    )

    top_n = st.slider(
        "Quantidade de recomendações:",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Buscar recomendações", type="primary"):

        if selected_user is None:
            st.warning("Selecione um usuário primeiro.")

        else:

            recommendations = model.recommend(
                user_id=selected_user,
                top_n=top_n
            )

            st.subheader("Jogos recomendados")

            if recommendations.empty:
                st.info(
                    "Não foram encontradas recomendações para este usuário."
                )

            else:

                games["id"] = games["id"].astype(str)
                recommendations["item_id"] = (
                    recommendations["item_id"].astype(str)
                )

                recommendations = recommendations.merge(
                    games,
                    left_on="item_id",
                    right_on="id",
                    how="inner"
                )

                if recommendations.empty:
                    st.warning(
                        "Os jogos recomendados não possuem informações "
                        "disponíveis no catálogo."
                    )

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
                                    f"**Pontuação:** {game['score']:.4f}"
                                )

                                st.write(
                                    f"**Gêneros:** "
                                    f"{game['genres'] or 'Não informado'}"
                                )

                                st.write(
                                    f"**Tags:** "
                                    f"{game['tags'] or 'Não informado'}"
                                )
